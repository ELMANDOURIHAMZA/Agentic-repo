"""Agent 4 — matching profil ↔ exigences, score calculé par du code déterministe.

Le LLM ne fournit qu'un verdict par exigence (match / partiel / absent / non_verifiable)
avec une preuve citée. Le code :

1. vérifie que la preuve figure dans le profil ET qu'elle concerne l'exigence
   (le libellé ou un synonyme connu doit y apparaître) — sinon le verdict devient « absent » ;
2. calcule l'expérience à partir des périodes datées (app/agents/experience.py) ;
3. relie le critère « diplôme » à la vérification documentaire de l'Agent 3 ;
4. applique les pondérations de la fiche (40/20/15/10/5/10), redistribuées entre les
   critères actifs ;
5. plafonne le score global quand l'identité ou le titulaire du diplôme est contredit
   par un justificatif, et signale la revue humaine obligatoire.

Le LLM n'écrit jamais le score : même entrée + même date de référence = même résultat.
"""

import json
import logging
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.agents.experience import summarize_experience
from app.agents.normalization import fold, mentions
from app.config import get_settings
from app.schemas.agent_outputs import (
    DocumentVerificationOut,
    ExtractedProfileOut,
    MatchingCriterionOut,
    MatchingOut,
    StructuredRequirementsOut,
)
from app.services.llm import LLMClient, LLMError
from app.services.presentation import review_reasons

logger = logging.getLogger(__name__)
_MAX_CONTRACT_ATTEMPTS = 2
_PROMPT = (Path(__file__).parent / "prompts" / "matching_agent.txt").read_text(encoding="utf-8")

DEFAULT_MATCHING_WEIGHTS = {
    "required_skills": 40.0,
    "experience": 20.0,
    "degree": 15.0,
    "preferred_skills": 10.0,
    "languages": 5.0,
    "documents": 10.0,
}
# Plafonds déterministes liés à la vérification documentaire (voir docs/SCORING.md).
IDENTITY_CONTRADICTION_CAP = 40.0  # identité CIN ou titulaire du diplôme contredits
DEGREE_DOUBT_CAP = 50.0  # diplôme partiellement contredit (titulaire partiel, intitulé, année)


def validate_matching_weights(weights: dict[str, float] = DEFAULT_MATCHING_WEIGHTS) -> None:
    if round(sum(weights.values()), 6) != 100:
        raise ValueError("Les pondérations du matching doivent totaliser 100.")


def configured_matching_weights() -> dict[str, float]:
    settings = get_settings()
    weights = {
        "required_skills": settings.matching_required_skills_weight,
        "experience": settings.matching_experience_weight,
        "degree": settings.matching_degree_weight,
        "preferred_skills": settings.matching_preferred_skills_weight,
        "languages": settings.matching_languages_weight,
        "documents": settings.matching_documents_weight,
    }
    validate_matching_weights(weights)
    return weights


class MatchingInput(BaseModel):
    requirements: StructuredRequirementsOut
    profile: ExtractedProfileOut
    document_verification: DocumentVerificationOut
    # Date de référence de l'analyse (postes en cours) : rend le score reproductible.
    reference_date: date | None = None


Verdict = Literal["match", "partiel", "absent", "non_verifiable"]

# Contrat unique de nommage des critères évalués par le LLM. Les critères
# « experience » et « documents » sont calculés par du code et ne sont jamais
# demandés au modèle.
DEGREE_ID = "degree"
REQUIRED_SKILL_PREFIX = "required_skill:"
PREFERRED_SKILL_PREFIX = "preferred_skill:"
REQUIRED_CERTIFICATION_PREFIX = "required_certification:"
LANGUAGE_PREFIX = "language:"
_DEGREE_WORDS = {
    "master",
    "licence",
    "license",
    "bachelor",
    "ingenieur",
    "engineer",
    "doctorat",
    "phd",
    "mba",
    "dut",
    "bts",
    "deug",
    "deust",
    "bac",
    "baccalaureat",
    "diplome",
    "degree",
    "msc",
    "bsc",
    "mastere",
    "cycle",
}


def required_skill_id(value: str) -> str:
    return f"{REQUIRED_SKILL_PREFIX}{value}"


def preferred_skill_id(value: str) -> str:
    return f"{PREFERRED_SKILL_PREFIX}{value}"


def required_certification_id(value: str) -> str:
    return f"{REQUIRED_CERTIFICATION_PREFIX}{value}"


def language_id(value: str) -> str:
    return f"{LANGUAGE_PREFIX}{value}"


def expected_criteria_ids(requirements: StructuredRequirementsOut) -> list[str]:
    """Liste exacte, ordonnée et sans doublon des identifiants que le LLM doit renvoyer."""
    ids: list[str] = []
    if requirements.required_degree.strip():
        ids.append(DEGREE_ID)
    ids.extend(required_skill_id(value) for value in requirements.required_skills)
    ids.extend(required_certification_id(value) for value in requirements.required_certifications)
    ids.extend(preferred_skill_id(value) for value in requirements.preferred_skills)
    ids.extend(language_id(value) for value in requirements.languages)
    return list(dict.fromkeys(ids))


class SemanticCriterionOut(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    verdict: Verdict
    justification: str = Field(default="", max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=10)


class SemanticEvaluationOut(BaseModel):
    criteria: list[SemanticCriterionOut] = Field(default_factory=list, max_length=200)


class MatchingAgentError(RuntimeError):
    """Erreur explicite de l'agent de matching."""


class CriteriaContractError(ValueError):
    """La sortie du LLM ne respecte pas la liste de critères attendus."""


def validate_criteria_contract(
    expected: list[str], semantic: SemanticEvaluationOut
) -> SemanticEvaluationOut:
    """Exige exactement un verdict par critère attendu, sans inconnu ni doublon.

    Les identifiants sont comparés sans tenir compte de la casse ni des espaces
    superflus, puis ramenés à leur forme canonique.
    """
    canonical = {" ".join(item.split()).casefold(): item for item in expected}
    seen: dict[str, SemanticCriterionOut] = {}
    unknown: list[str] = []
    duplicates: list[str] = []
    for item in semantic.criteria:
        key = " ".join(item.name.split()).casefold()
        target = canonical.get(key)
        if target is None:
            unknown.append(item.name)
        elif target in seen:
            duplicates.append(target)
        else:
            seen[target] = item.model_copy(update={"name": target})
    missing = [item for item in expected if item not in seen]
    if unknown or duplicates or missing:
        raise CriteriaContractError(
            f"Critères inconnus: {unknown}; doublons: {duplicates}; manquants: {missing}."
        )
    return SemanticEvaluationOut(criteria=[seen[item] for item in expected])


# Unification des variantes arabes courantes (alef, ya, ta marbuta) et suppression du tatweel.
_ARABIC_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ـ": None})


def _norm(value: str) -> str:
    """Normalise un texte multilingue (français, anglais, arabe) pour comparer sans accent."""
    decomposed = unicodedata.normalize("NFKD", value)
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    plain = plain.translate(_ARABIC_FOLD).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w+#.]+|_", " ", plain)).strip()


def _profile_text(profile: ExtractedProfileOut) -> str:
    values = [
        *profile.education,
        *profile.diplomas,
        *profile.skills,
        *profile.certifications,
        *profile.languages,
        *profile.professional_contributions,
    ]
    for experience in profile.experiences:
        values.extend(
            item
            for item in (
                experience.position,
                experience.employer,
                experience.period_text or "",
                str(experience.duration_months) if experience.duration_months is not None else "",
                experience.start_date.isoformat() if experience.start_date else "",
                experience.end_date.isoformat() if experience.end_date else "",
            )
            if item
        )
    values.extend(
        item
        for project in profile.projects
        for item in (project.name, project.description, *project.technologies)
    )
    return _norm(" ".join(values))


_VERDICT_SCORES = {"match": 100.0, "partiel": 50.0, "absent": 0.0, "non_verifiable": 0.0}


def _verdict_score(verdict: str) -> float:
    return _VERDICT_SCORES[verdict]


def _experience_months(profile: ExtractedProfileOut, as_of: date) -> tuple[int, bool]:
    """(mois d'expérience retenus, présence d'une période non vérifiable)."""
    summary = summarize_experience(profile, as_of)
    return summary.months, summary.has_unverified_period


def _target_of(identifier: str) -> str:
    return identifier.split(":", 1)[1] if ":" in identifier else identifier


def _evidence_is_relevant(
    identifier: str, evidence: str, requirements: StructuredRequirementsOut
) -> bool:
    """La preuve doit concerner l'exigence : libellé ou synonyme connu présent."""
    if identifier == DEGREE_ID:
        wanted = {t for t in fold(requirements.required_degree).split() if len(t) > 2}
        words = set(fold(evidence).split())
        return bool(words & (wanted | _DEGREE_WORDS))
    return mentions(evidence, _target_of(identifier))


class MatchingAgent:
    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client
        self._weights = configured_matching_weights()

    def run(self, data: MatchingInput) -> MatchingOut:
        safe_profile = data.profile.model_copy(
            update={
                "declared_identity": data.profile.declared_identity.model_copy(
                    update={"first_name": None, "last_name": None, "birth_date": None}
                )
            }
        )
        expected = expected_criteria_ids(data.requirements)
        verification_payload = json.dumps(
            {"compliance_level": data.document_verification.compliance_level}
        )
        base_request = (
            f"<exigences>\n{data.requirements.model_dump_json()}\n</exigences>\n"
            f"<profil_non_fiable>\n{safe_profile.model_dump_json(exclude_none=True)}\n"
            "</profil_non_fiable>\n"
            f"<verification>\n{verification_payload}\n</verification>\n"
            "<criteres_attendus>\n"
            f"{json.dumps(expected, ensure_ascii=False)}\n</criteres_attendus>"
        )
        semantic = SemanticEvaluationOut()
        previous_error: str | None = None
        for _attempt in range(_MAX_CONTRACT_ATTEMPTS):
            request = base_request
            if previous_error:
                request += (
                    f"\n<erreur_validation_precedente>\n{previous_error}\n"
                    "</erreur_validation_precedente>"
                )
            try:
                raw = self._llm_client.generate_structured(_PROMPT, request, SemanticEvaluationOut)
            except (LLMError, ValueError, TypeError) as exc:
                logger.error("MatchingAgent échoué: %s", type(exc).__name__)
                raise MatchingAgentError("L'évaluation du matching a échoué.") from exc
            try:
                semantic = validate_criteria_contract(expected, raw)
                break
            except CriteriaContractError as exc:
                previous_error = str(exc)
                logger.warning("MatchingAgent contrat de critères rejeté: %s", previous_error)
        else:
            raise MatchingAgentError("Le LLM n'a pas respecté la liste des critères attendus.")
        return self._calculate(data, semantic)

    # ------------------------------------------------------------------ calcul
    def _calculate(self, data: MatchingInput, semantic: SemanticEvaluationOut) -> MatchingOut:
        profile_text = _profile_text(data.profile)
        evaluations = {
            item.name: self._verified(item, profile_text, data.requirements)
            for item in semantic.criteria
        }
        reference_date = data.reference_date or date.today()
        active = self._active_criteria(data.requirements)
        active_total = sum(self._weights[name] for name in active)
        lists: dict[str, list[str]] = {
            key: []
            for key in (
                "matching_skills",
                "missing_skills",
                "matching_certifications",
                "missing_certifications",
                "partial_skills",
                "matching_preferred_skills",
                "missing_preferred_skills",
                "matching_languages",
                "missing_languages",
                "not_verifiable",
            )
        }
        details: list[MatchingCriterionOut] = []
        weighted_score = 0.0
        for criterion in active:
            score, justification, evidence = self._criterion_score(
                criterion, data, evaluations, lists, reference_date
            )
            effective_weight = self._weights[criterion] / active_total * 100
            details.append(
                MatchingCriterionOut(
                    name=criterion,
                    score=round(score, 2),
                    weight=effective_weight,
                    justification=justification[:1000],
                    evidence=evidence[:50],
                )
            )
            weighted_score += score * effective_weight / 100
        uncapped = round(max(0.0, min(100.0, weighted_score)), 1)
        cap, cap_reason = self._global_cap(data.document_verification)
        final = min(uncapped, cap) if cap is not None else uncapped
        reasons = review_reasons(data.document_verification.model_dump())
        if cap is not None and final < uncapped:
            reasons.append(cap_reason)
        if lists["not_verifiable"]:
            reasons.append(
                "Exigence(s) non vérifiable(s) : " + ", ".join(lists["not_verifiable"]) + "."
            )
        return MatchingOut(
            global_score=final,
            criteria=details,
            review_required=bool(reasons),
            review_reasons=list(dict.fromkeys(reasons)),
            score_cap=cap if cap is not None and final < uncapped else None,
            uncapped_score=uncapped if cap is not None and final < uncapped else None,
            reference_date=reference_date,
            **{key: list(dict.fromkeys(values)) for key, values in lists.items()},
        )

    @staticmethod
    def _global_cap(verification: DocumentVerificationOut) -> tuple[float | None, str]:
        """Plafond si un justificatif contredit l'identité du candidat (gravité élevée)."""
        severe = [
            item
            for item in verification.inconsistencies
            if item.severity == "high" and item.kind in {"identity", "diploma_holder"}
        ]
        if not severe:
            return None, ""
        fields = ", ".join(sorted({item.field for item in severe}))
        return IDENTITY_CONTRADICTION_CAP, (
            f"Score plafonné à {IDENTITY_CONTRADICTION_CAP:.0f}/100 : identité contredite par "
            f"un justificatif ({fields}) ; le profil déclaré n'est pas considéré comme vérifié."
        )

    @staticmethod
    def _active_criteria(requirements: StructuredRequirementsOut) -> list[str]:
        active = ["documents"]
        if requirements.required_skills or requirements.required_certifications:
            active.append("required_skills")
        if requirements.minimum_experience_years > 0:
            active.append("experience")
        if requirements.required_degree.strip():
            active.append("degree")
        if requirements.preferred_skills:
            active.append("preferred_skills")
        if requirements.languages:
            active.append("languages")
        return active

    @staticmethod
    def _verified(
        item: SemanticCriterionOut,
        profile_text: str,
        requirements: StructuredRequirementsOut | None = None,
    ) -> SemanticCriterionOut:
        if item.verdict in {"absent", "non_verifiable"}:
            return item
        if not item.evidence:
            return item.model_copy(
                update={"verdict": "absent", "justification": "Aucune preuve fournie par le LLM."}
            )
        normalized = [_norm(evidence) for evidence in item.evidence]
        if any(not text or text not in profile_text for text in normalized):
            return item.model_copy(
                update={
                    "verdict": "absent",
                    "evidence": [],
                    "justification": "Preuve citée absente du profil : verdict ramené à absent.",
                }
            )
        if requirements is not None and not any(
            _evidence_is_relevant(item.name, evidence, requirements) for evidence in item.evidence
        ):
            return item.model_copy(
                update={
                    "verdict": "absent",
                    "evidence": [],
                    "justification": (
                        f"Preuve sans rapport avec « {_target_of(item.name)} » : "
                        "verdict ramené à absent."
                    ),
                }
            )
        return item

    def _criterion_score(
        self,
        criterion: str,
        data: MatchingInput,
        evaluations: dict[str, SemanticCriterionOut],
        lists: dict[str, list[str]],
        reference_date: date,
    ) -> tuple[float, str, list[str]]:
        if criterion == "documents":
            statuses = data.document_verification.document_status
            detail = ", ".join(f"{k} : {v}" for k, v in statuses.items())
            return (
                data.document_verification.compliance_level,
                "Conformité documentaire déterministe (Agent 3)"
                + (f" — {detail}." if detail else "."),
                [],
            )
        if criterion == "experience":
            return self._experience_score(data, reference_date)
        if criterion == "degree":
            return self._degree_score(data, evaluations, lists)
        if criterion == "languages":
            return self._aggregate_items(
                LANGUAGE_PREFIX,
                data.requirements.languages,
                evaluations,
                lists["matching_languages"],
                lists["missing_languages"],
                lists,
            )
        if criterion == "required_skills":
            return self._aggregate_required_items(data, evaluations, lists)
        return self._aggregate_items(
            PREFERRED_SKILL_PREFIX,
            data.requirements.preferred_skills,
            evaluations,
            lists["matching_preferred_skills"],
            lists["missing_preferred_skills"],
            lists,
        )

    @staticmethod
    def _experience_score(
        data: MatchingInput, reference_date: date
    ) -> tuple[float, str, list[str]]:
        summary = summarize_experience(data.profile, reference_date)
        required = data.requirements.minimum_experience_years
        justification = (
            f"{summary.years:.1f} année(s) sur périodes professionnelles dédupliquées "
            f"pour {required:.1f} exigée(s) (date de référence {reference_date.isoformat()})."
        )
        if summary.year_precision:
            justification += (
                " Certaines périodes ne sont datées qu'à l'année : durée minimale certaine retenue."
            )
        if summary.has_unverified_period:
            justification += (
                " Durée totale partiellement non vérifiable; seules les périodes datées "
                "et la plus longue durée explicitement déclarée sont retenues."
            )
        return min(100.0, summary.years / required * 100), justification, summary.lines

    @staticmethod
    def _degree_score(
        data: MatchingInput,
        evaluations: dict[str, SemanticCriterionOut],
        lists: dict[str, list[str]],
    ) -> tuple[float, str, list[str]]:
        item = evaluations.get(DEGREE_ID)
        if item is None:  # inatteignable : le contrat de critères est validé avant le calcul
            raise MatchingAgentError(f"Verdict manquant pour le critère {DEGREE_ID}.")
        score = _verdict_score(item.verdict)
        justification = item.justification or "Verdict sémantique du diplôme."
        degree_issues = [
            entry
            for entry in data.document_verification.inconsistencies
            if entry.kind in {"diploma_holder", "diploma_title", "year"}
        ]
        holder_high = [
            e for e in degree_issues if e.kind == "diploma_holder" and e.severity == "high"
        ]
        doubtful = [
            e for e in degree_issues if e.severity in {"medium", "high"} and e not in holder_high
        ]
        required = data.requirements.required_degree
        if item.verdict == "non_verifiable":
            lists["not_verifiable"].append(f"Diplôme : {required}")
        if holder_high and score > 0:
            lists["not_verifiable"].append(f"Diplôme : {required}")
            return (
                0.0,
                "Diplôme déclaré dans le CV mais contredit par le justificatif "
                "(titulaire différent du candidat) : non retenu.",
                item.evidence,
            )
        if doubtful and score > DEGREE_DOUBT_CAP:
            fields = ", ".join(sorted({e.field for e in doubtful}))
            return (
                DEGREE_DOUBT_CAP,
                f"{justification} Plafonné à {DEGREE_DOUBT_CAP:.0f} : justificatif partiellement "
                f"contradictoire ({fields}).",
                item.evidence,
            )
        status = data.document_verification.document_status.get("diploma")
        if status in {"illisible", "manquant"} and score > 0:
            justification += f" Diplôme non confirmé par le justificatif ({status})."
        return score, justification, item.evidence

    @staticmethod
    def _record(
        value: str,
        verdict: str,
        matched: list[str],
        missing: list[str],
        lists: dict[str, list[str]],
    ) -> None:
        if verdict == "match":
            matched.append(value)
        elif verdict == "partiel":
            lists["partial_skills"].append(value)
        elif verdict == "non_verifiable":
            lists["not_verifiable"].append(value)
            missing.append(value)
        else:
            missing.append(value)

    def _aggregate_required_items(
        self,
        data: MatchingInput,
        evaluations: dict[str, SemanticCriterionOut],
        lists: dict[str, list[str]],
    ) -> tuple[float, str, list[str]]:
        """Compétences et certifications obligatoires partagent le même poids (40 %)."""
        scores: list[float] = []
        evidence: list[str] = []
        for prefix, values, matched, missing in (
            (
                REQUIRED_SKILL_PREFIX,
                data.requirements.required_skills,
                lists["matching_skills"],
                lists["missing_skills"],
            ),
            (
                REQUIRED_CERTIFICATION_PREFIX,
                data.requirements.required_certifications,
                lists["matching_certifications"],
                lists["missing_certifications"],
            ),
        ):
            for value in values:
                item = evaluations.get(f"{prefix}{value}")
                if item is None:
                    raise MatchingAgentError(f"Verdict manquant pour {prefix}{value}.")
                scores.append(_verdict_score(item.verdict))
                self._record(value, item.verdict, matched, missing, lists)
                if item.verdict in {"match", "partiel"}:
                    evidence.extend(item.evidence)
        if not scores:
            return 100.0, "Aucune compétence/certification obligatoire.", []
        return (
            sum(scores) / len(scores),
            "Moyenne des compétences et certifications obligatoires "
            "(match = 100, partiel = 50, absent ou non vérifiable = 0).",
            evidence,
        )

    def _aggregate_items(
        self,
        prefix: str,
        values: list[str],
        evaluations: dict[str, SemanticCriterionOut],
        matched: list[str],
        missing: list[str],
        lists: dict[str, list[str]],
    ) -> tuple[float, str, list[str]]:
        scores: list[float] = []
        evidence: list[str] = []
        for value in values:
            item = evaluations.get(f"{prefix}{value}")
            if item is None:  # inatteignable : contrat validé avant le calcul
                raise MatchingAgentError(f"Verdict manquant pour {prefix}{value}.")
            scores.append(_verdict_score(item.verdict))
            self._record(value, item.verdict, matched, missing, lists)
            if item.verdict in {"match", "partiel"}:
                evidence.extend(item.evidence)
        return (
            sum(scores) / len(scores),
            "Moyenne des verdicts par élément (match = 100, partiel = 50, absent = 0).",
            evidence,
        )
