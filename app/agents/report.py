"""Agent 5 — rédaction du rapport explicable, contrôlé par du code déterministe.

Le LLM rédige les points forts, les manques et la conclusion. Le code :

* réaligne les scores, poids et incohérences sur les sorties vérifiées des agents 3 et 4 ;
* vérifie chaque point fort (ancré dans le profil extrait, aucune compétence absente ou
  inventée) et chaque manque (ancré dans un résultat réel du matching) ;
* ajoute les manques obligatoires oubliés et une phrase de synthèse chiffrée ;
* rejette les conclusions dont le ton contredit le score ou qui recommandent une décision ;
* bloque les vraies données sensibles (numéro d'identité, date de naissance, nom du
  candidat) sans interdire de signaler qu'une CIN est illisible ou non vérifiable.

En cas de sortie invalide, le LLM est relancé une fois avec l'erreur ; si la sortie reste
invalide, les éléments fautifs sont remplacés par leur version déterministe. Seule une
erreur d'appel au fournisseur fait échouer l'agent (statut « Erreur de traitement »).
"""

import logging
import math
import re
from pathlib import Path

from pydantic import BaseModel

from app.agents.normalization import TECH_TERMS, contains_term, fold, mentions
from app.schemas.agent_outputs import (
    DocumentVerificationOut,
    ExtractedProfileOut,
    MatchingOut,
    ReportOut,
    StructuredRequirementsOut,
)
from app.schemas.candidate import CandidateResultView, build_candidate_view
from app.services.llm import LLMClient, LLMError

logger = logging.getLogger(__name__)
_PROMPT = (Path(__file__).parent / "prompts" / "report_agent.txt").read_text(encoding="utf-8")
_HUMAN_REMINDER = "Le score est une aide à la décision ; la décision finale appartient à un humain."
_MAX_ATTEMPTS = 2

# Vraies données sensibles : numéro d'identité, date complète, mention de naissance.
_ID_NUMBER = re.compile(r"(?<![\w*])[A-Z]{1,2}\d{5,8}(?!\w)")
_FULL_DATE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)\d{2}\b")
_BIRTH = re.compile(
    r"(?i)\b(?:date\s+de\s+naissance|n[ée]e?\s+le|birth\s*date|date\s+of\s+birth)\b"
)
_ID_NUMBER_MENTION = re.compile(
    r"(?i)\b(?:num[ée]ro|n°|no\.?)\s*(?:de\s+(?:la\s+)?)?cin\s*[:#]?\s*\w*\d"
)

_HIRING_DECISION = re.compile(
    r"(?i)\b(?:recommand\w*|embauch\w*|recrut(?:er|ez|ons)|à\s+retenir|rejet\w*|refus\w*|"
    r"écart(?:er|é)|ne\s+pas\s+retenir|hire|reject\w*)\b"
)
_SUPERLATIVE = re.compile(
    r"(?i)\b(?:excellent\w*|parfait\w*|idéal\w*|exceptionnel\w*|remarquable\w*|"
    r"irréprochable\w*|total(?:e|ement)?|parfaitement|outstanding|perfect\w*)\b"
)
_NEGATIVE = re.compile(r"(?i)\b(?:très\s+faible|inadapt\w*|insuffisant\w*|médiocre\w*|inapte)\b")
_SCORE_MENTION = re.compile(r"(\d{1,3}(?:[.,]\d+)?)\s*/\s*100")

_CRITERION_WORDS = {
    "required_skills": ("compétence", "competence", "skill", "certification"),
    "experience": ("expérience", "experience", "ancienneté"),
    "degree": ("diplôme", "diplome", "formation", "master", "licence", "degree"),
    "preferred_skills": ("compétence", "competence", "souhaité"),
    "languages": ("langue", "language", "linguistique"),
    "documents": ("document", "justificatif", "cohérence", "conformité", "incohérence", "cin"),
}


def score_band(score: float) -> str:
    if score >= 75:
        return "élevée"
    if score >= 50:
        return "moyenne"
    return "faible"


class ReportInput(BaseModel):
    requirements: StructuredRequirementsOut
    profile: ExtractedProfileOut
    document_verification: DocumentVerificationOut
    matching: MatchingOut


class ReportAgentError(RuntimeError):
    """Erreur explicite de l'agent de rapport (appel au fournisseur impossible)."""


class ReportAgent:
    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    # ------------------------------------------------------------------ exécution
    def run(self, data: ReportInput) -> ReportOut:
        safe_profile = data.profile.model_copy(
            update={
                "declared_identity": data.profile.declared_identity.model_copy(
                    update={"first_name": None, "last_name": None, "birth_date": None}
                )
            }
        )
        safe_verification = self._redact_verification(data.document_verification)
        base_request = (
            f"<exigences>\n{data.requirements.model_dump_json()}\n</exigences>\n"
            f"<profil_non_fiable>\n{safe_profile.model_dump_json(exclude_none=True)}\n"
            "</profil_non_fiable>\n"
            f"<verification>\n{safe_verification.model_dump_json()}\n</verification>\n"
            f"<matching>\n{data.matching.model_dump_json()}\n</matching>"
        )
        previous_errors: list[str] = []
        report: ReportOut | None = None
        problems: list[str] = []
        for attempt in range(_MAX_ATTEMPTS):
            request = base_request
            if previous_errors:
                request += (
                    "\n<erreur_validation_precedente>\n"
                    + "\n".join(previous_errors)
                    + "\n</erreur_validation_precedente>"
                )
            try:
                report = self._llm_client.generate_structured(_PROMPT, request, ReportOut)
            except (LLMError, ValueError, TypeError) as exc:
                logger.error("ReportAgent échoué: %s", type(exc).__name__)
                raise ReportAgentError("La génération du rapport a échoué.") from exc
            problems = self.find_problems(data, report)
            if not problems:
                mode = "llm" if attempt == 0 else "llm_corrected"
                return self._finalize(data, report, mode, [])
            previous_errors = problems
            logger.warning("ReportAgent sortie rejetée (%d problème(s)).", len(problems))
        assert report is not None
        return self._finalize(data, report, "deterministic_fallback", problems)

    # ------------------------------------------------------------------ contrôles
    @classmethod
    def find_problems(cls, data: ReportInput, report: ReportOut) -> list[str]:
        """Liste les problèmes de la rédaction du LLM (vide si le rapport est acceptable)."""
        problems: list[str] = []
        problems += [
            f"Point fort non justifié : {item}"
            for item in report.strengths
            if cls._strength_problem(data, item)
        ]
        problems += [
            f"Manque non justifié : {item}" for item in report.gaps if cls._gap_problem(data, item)
        ]
        conclusion_problem = cls._conclusion_problem(data, report.conclusion)
        if conclusion_problem:
            problems.append(conclusion_problem)
        for text in [report.conclusion, *report.strengths, *report.gaps]:
            leak = cls._sensitive_problem(data, text)
            if leak:
                problems.append(leak)
        return problems

    @staticmethod
    def _profile_corpus(profile: ExtractedProfileOut) -> str:
        values = [
            *profile.skills,
            *profile.certifications,
            *profile.languages,
            *profile.diplomas,
            *profile.education,
            *profile.professional_contributions,
        ]
        for experience in profile.experiences:
            values += [experience.position, experience.employer]
        for project in profile.projects:
            values += [project.name, project.description, *project.technologies]
        return " ; ".join(values)

    @classmethod
    def _requirement_items(cls, data: ReportInput) -> list[str]:
        requirements = data.requirements
        return [
            *requirements.required_skills,
            *requirements.preferred_skills,
            *requirements.required_certifications,
            *requirements.languages,
        ]

    @classmethod
    def _unsupported_terms(cls, data: ReportInput, text: str) -> list[str]:
        """Compétences citées dans ``text`` mais absentes du profil extrait."""
        corpus = cls._profile_corpus(data.profile)
        matching = data.matching
        absent = [
            *matching.missing_skills,
            *matching.missing_preferred_skills,
            *matching.missing_languages,
            *matching.missing_certifications,
            *matching.not_verifiable,
        ]
        cited = [item for item in absent if mentions(text, item)]
        cited += [
            term for term in TECH_TERMS if contains_term(text, term) and not mentions(corpus, term)
        ]
        return sorted(set(cited))

    @classmethod
    def _strength_problem(cls, data: ReportInput, text: str) -> bool:
        if cls._unsupported_terms(data, text):
            return True
        corpus = cls._profile_corpus(data.profile)
        anchors = [
            *data.matching.matching_skills,
            *data.matching.matching_preferred_skills,
            *data.matching.matching_languages,
            *data.matching.matching_certifications,
            *data.profile.skills,
            *data.profile.certifications,
            *data.profile.languages,
        ]
        if any(mentions(text, item) for item in anchors):
            return False
        strong = {c.name for c in data.matching.criteria if c.score >= 70}
        if any(
            word in fold(text)
            for name in strong
            for word in map(fold, _CRITERION_WORDS.get(name, ()))
        ):
            return False
        # Dernier recours : le point fort reprend un élément textuel du profil.
        words = {w for w in fold(text).split() if len(w) > 3}
        return not any(w in fold(corpus).split() for w in words)

    @classmethod
    def _gap_problem(cls, data: ReportInput, text: str) -> bool:
        matching = data.matching
        missing = [
            *matching.missing_skills,
            *matching.missing_preferred_skills,
            *matching.missing_languages,
            *matching.missing_certifications,
            *matching.partial_skills,
            *matching.not_verifiable,
        ]
        if any(mentions(text, item) for item in missing):
            return False
        # Un manque ne doit pas présenter comme absente une compétence identifiée.
        present = [
            *matching.matching_skills,
            *matching.matching_preferred_skills,
            *matching.matching_languages,
            *matching.matching_certifications,
        ]
        if any(mentions(text, item) for item in present):
            return True
        weak = {c.name for c in matching.criteria if c.score < 100}
        if data.document_verification.inconsistencies:
            weak.add("documents")
        return not any(
            word in fold(text)
            for name in weak
            for word in map(fold, _CRITERION_WORDS.get(name, ()))
        )

    @staticmethod
    def _conclusion_problem(data: ReportInput, conclusion: str) -> str | None:
        score = data.matching.global_score
        if _HIRING_DECISION.search(conclusion):
            return "La conclusion recommande une décision de recrutement (interdit)."
        if score < 75 and _SUPERLATIVE.search(conclusion):
            return f"Conclusion trop élogieuse pour un score de {score}/100."
        if score >= 75 and _NEGATIVE.search(conclusion):
            return f"Conclusion trop négative pour un score de {score}/100."
        for raw in _SCORE_MENTION.findall(conclusion):
            if not math.isclose(float(raw.replace(",", ".")), score, abs_tol=0.5):
                return f"La conclusion cite un score ({raw}/100) différent de {score}/100."
        return None

    @staticmethod
    def _sensitive_problem(data: ReportInput, text: str) -> str | None:
        """Bloque les vraies données personnelles ; le mot « CIN » seul est autorisé."""
        if _ID_NUMBER.search(text) or _ID_NUMBER_MENTION.search(text):
            return "Le rapport contient un numéro d'identification."
        if _FULL_DATE.search(text) or _BIRTH.search(text):
            return "Le rapport contient une date de naissance ou une date personnelle."
        identity = data.profile.declared_identity
        names = [identity.first_name, identity.last_name]
        names += [data.document_verification.cin_info.get(k) for k in ("first_name", "last_name")]
        holder = data.document_verification.diploma_info.get("holder")
        names += holder.split() if holder else []
        for name in names:
            if name and len(name) > 2 and name != "[masqué]" and contains_term(text, name):
                return "Le rapport cite l'identité du candidat (interdit dans le texte rédigé)."
        return None

    # ------------------------------------------------------------------ finalisation
    @classmethod
    def _finalize(
        cls, data: ReportInput, report: ReportOut, mode: str, problems: list[str]
    ) -> ReportOut:
        notes: list[str] = []
        strengths = [
            item
            for item in report.strengths
            if not cls._strength_problem(data, item) and not cls._sensitive_problem(data, item)
        ]
        if len(strengths) != len(report.strengths):
            notes.append(
                f"{len(report.strengths) - len(strengths)} point(s) fort(s) non justifié(s) "
                "par le profil retiré(s)."
            )
        replaced = not strengths
        if not strengths:
            strengths = cls.deterministic_strengths(data)
        gaps = [
            item
            for item in report.gaps
            if not cls._gap_problem(data, item) and not cls._sensitive_problem(data, item)
        ]
        if len(gaps) != len(report.gaps):
            notes.append(f"{len(report.gaps) - len(gaps)} manque(s) non justifié(s) retiré(s).")
        for gap in cls.deterministic_gaps(data):
            if not any(fold(gap.split(" : ", 1)[-1]) in fold(existing) for existing in gaps):
                gaps.append(gap)
        conclusion = report.conclusion
        if cls._conclusion_problem(data, conclusion) or cls._sensitive_problem(data, conclusion):
            notes.append("Conclusion du LLM remplacée par une conclusion déterministe.")
            conclusion = cls.deterministic_conclusion(data)
            replaced = True
        summary = cls.summary_sentence(data)
        if summary not in conclusion:
            conclusion = f"{summary} {conclusion}"
        if _HUMAN_REMINDER.casefold() not in conclusion.casefold():
            conclusion = f"{conclusion.rstrip().rstrip('.')}. {_HUMAN_REMINDER}"
        if problems:
            notes.insert(
                0, f"Sortie du LLM rejetée {_MAX_ATTEMPTS} fois ; éléments non conformes retirés."
            )
            # Repli déterministe seulement si le cœur du rapport n'est plus celui du LLM.
            mode = "deterministic_fallback" if replaced else "llm_corrected"
        return ReportOut(
            strengths=strengths,
            gaps=gaps,
            inconsistencies=cls.verified_inconsistencies(data),
            criteria=[
                ReportOut.Criterion(
                    name=c.name,
                    score=c.score,
                    weight=c.weight,
                    justification=c.justification,
                    evidence=c.evidence,
                )
                for c in data.matching.criteria
            ],
            conclusion=conclusion[:2000],
            human_decision_reminder=_HUMAN_REMINDER,
            generation_mode=mode if not notes or mode != "llm" else "llm_corrected",
            validation_notes=notes,
        )

    @staticmethod
    def verified_inconsistencies(data: ReportInput) -> list[str]:
        """Incohérences issues de l'Agent 3, recopiées telles quelles (vue administrateur)."""
        return [
            f"{item.field}: {item.cv_value} / {item.document_value}"
            for item in data.document_verification.inconsistencies
        ]

    @staticmethod
    def summary_sentence(data: ReportInput) -> str:
        matching = data.matching
        sentence = (
            f"Score global : {matching.global_score:.1f}/100 "
            f"(adéquation {score_band(matching.global_score)})."
        )
        if matching.score_cap is not None:
            sentence += (
                f" Score plafonné à {matching.score_cap:.0f}/100 par la règle de vérification "
                f"documentaire (score avant plafond : {matching.uncapped_score:.1f}/100)."
            )
        if matching.review_required:
            sentence += " Revue humaine obligatoire : " + " ".join(matching.review_reasons)
        return sentence

    @staticmethod
    def deterministic_strengths(data: ReportInput) -> list[str]:
        matching = data.matching
        items: list[str] = []
        if matching.matching_skills:
            items.append(
                "Compétences obligatoires identifiées : " + ", ".join(matching.matching_skills)
            )
        if matching.matching_preferred_skills:
            items.append(
                "Compétences souhaitées identifiées : "
                + ", ".join(matching.matching_preferred_skills)
            )
        if matching.matching_languages:
            items.append("Langues identifiées : " + ", ".join(matching.matching_languages))
        for criterion in matching.criteria:
            if criterion.name in {"experience", "degree"} and criterion.score >= 70:
                label = "Expérience" if criterion.name == "experience" else "Diplôme / formation"
                items.append(f"{label} : {criterion.justification}")
        return items or ["Aucun point fort vérifiable n'a été identifié."]

    @staticmethod
    def deterministic_gaps(data: ReportInput) -> list[str]:
        matching = data.matching
        gaps = [f"Compétence obligatoire non identifiée : {v}" for v in matching.missing_skills]
        gaps += [
            f"Certification obligatoire non identifiée : {v}"
            for v in matching.missing_certifications
        ]
        gaps += [
            f"Compétence souhaitée non identifiée : {v}" for v in matching.missing_preferred_skills
        ]
        gaps += [f"Langue non identifiée : {v}" for v in matching.missing_languages]
        gaps += [f"Élément seulement partiel : {v}" for v in matching.partial_skills]
        gaps += [f"Élément non vérifiable : {v}" for v in matching.not_verifiable]
        for criterion in matching.criteria:
            if criterion.name == "experience" and criterion.score < 100:
                gaps.append(f"Expérience inférieure à l'exigence : {criterion.justification}")
        return gaps

    @classmethod
    def deterministic_conclusion(cls, data: ReportInput) -> str:
        matching = data.matching
        missing = len(matching.missing_skills) + len(matching.missing_certifications)
        points = len(data.document_verification.inconsistencies)
        return (
            f"Le profil présente une adéquation {score_band(matching.global_score)} avec l'offre ; "
            f"{missing} exigence(s) obligatoire(s) non identifiée(s) et "
            f"{points} point(s) documentaire(s) à examiner."
        )

    @staticmethod
    def _redact_verification(verification: DocumentVerificationOut) -> DocumentVerificationOut:
        """Masque l'identité avant l'envoi au LLM ; les valeurs réelles restent côté admin."""
        identity_fields = {
            "prénom",
            "nom",
            "identité",
            "prénom du titulaire du diplôme",
            "nom du titulaire du diplôme",
            "titulaire du diplôme",
        }
        inconsistencies = [
            item.model_copy(
                update={"cv_value": "[identité masquée]", "document_value": "[identité masquée]"}
            )
            if item.field in identity_fields
            else item
            for item in verification.inconsistencies
        ]
        diploma_info = dict(verification.diploma_info)
        for field in ("holder", "holder_first_name", "holder_last_name"):
            if diploma_info.get(field):
                diploma_info[field] = "[identité masquée]"
        cin_info = dict(verification.cin_info)
        for field in ("first_name", "last_name", "full_name", "birth_date", "cin_number"):
            if cin_info.get(field):
                cin_info[field] = "[masqué]"
        return verification.model_copy(
            update={
                "diploma_info": diploma_info,
                "cin_info": cin_info,
                "inconsistencies": inconsistencies,
            }
        )

    @staticmethod
    def candidate_view(data: ReportInput) -> CandidateResultView:
        return build_candidate_view(
            global_score=data.matching.global_score,
            matching_skills=data.matching.matching_skills,
            missing_skills=data.matching.missing_skills,
            missing_preferred_skills=data.matching.missing_preferred_skills,
            missing_languages=data.matching.missing_languages,
            compliance_level=data.document_verification.compliance_level,
            has_inconsistencies=bool(data.document_verification.inconsistencies),
        )
