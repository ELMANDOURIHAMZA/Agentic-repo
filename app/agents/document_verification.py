"""Agent 3 — vérification des justificatifs (diplôme, CIN) contre le profil extrait du CV.

* Le LLM extrait uniquement les faits académiques NON identifiants du diplôme
  (intitulé, établissement, année). Le texte de la CIN n'est jamais transmis au LLM.
* L'identité (CIN, titulaire du diplôme) est lue localement par des libellés précis.
* La comparaison et le niveau de conformité sont calculés par du code déterministe.
* Chaque justificatif reçoit un statut : conforme, incohérent, illisible,
  non vérifiable ou manquant. Une illisibilité n'est jamais présentée comme une fraude.
"""

import logging
import re
import unicodedata
from difflib import SequenceMatcher
from itertools import permutations
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.agent_outputs import (
    DocumentStatus,
    DocumentVerificationOut,
    ExtractedProfileOut,
    InconsistencyOut,
)
from app.services.llm import LLMClient, LLMError
from app.services.privacy import redact_personal_data

logger = logging.getLogger(__name__)
_PROMPT = (Path(__file__).parent / "prompts" / "document_verification_agent.txt").read_text(
    encoding="utf-8"
)
_MASKED = "[masqué]"


class DocumentVerificationInput(BaseModel):
    diploma_text: str | None = Field(default=None, max_length=100_000)
    cin_text: str | None = Field(default=None, max_length=100_000)
    cv_profile: ExtractedProfileOut
    diploma_read_error: str | None = Field(default=None, max_length=300)
    cin_read_error: str | None = Field(default=None, max_length=300)
    # Justificatif non déposé (distinct d'un document déposé mais illisible).
    diploma_missing: bool = False
    cin_missing: bool = False


class DiplomaFactsOut(BaseModel):
    """Only non-identifying academic facts are sent to the external LLM."""

    model_config = ConfigDict(extra="forbid")
    diploma_title: str | None = Field(default=None, max_length=300)
    institution: str | None = Field(default=None, max_length=300)
    graduation_year: int | None = Field(default=None, ge=1900, le=2100)


class VerificationExtractionOut(BaseModel):
    """Internal result; identity fields are extracted locally, never by the LLM."""

    first_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    full_name: str | None = Field(default=None, max_length=200)
    birth_date: str | None = Field(default=None, max_length=30)
    cin_number: str | None = Field(default=None, max_length=100)
    diploma_holder_first_name: str | None = Field(default=None, max_length=100)
    diploma_holder_last_name: str | None = Field(default=None, max_length=100)
    diploma_holder_full_name: str | None = Field(default=None, max_length=200)
    diploma_title: str | None = Field(default=None, max_length=300)
    institution: str | None = Field(default=None, max_length=300)
    graduation_year: int | None = Field(default=None, ge=1900, le=2100)


class DocumentVerificationAgentError(RuntimeError):
    """Erreur explicite de l'agent de vérification documentaire."""


# --------------------------------------------------------------------------- libellés
# Chaque libellé est une expression régulière complète ; l'ordre n'a pas d'importance
# car un libellé simple (« nom ») exige un séparateur explicite juste après lui :
# « Nom de l'établissement », « Nombre d'heures » ou « Nom et prénom » ne sont donc
# jamais lus comme un nom de famille.
_FIRST_LABELS = (
    r"pr[ée]noms?",
    r"first\s+names?",
    r"given\s+names?",
    "الاسم الشخصي",
    "الإسم الشخصي",
    "الاسم الأول",
    "الإسم الأول",
)
_LAST_LABELS = (
    r"nom",
    r"nom\s+de\s+famille",
    r"last\s+name",
    r"surname",
    r"family\s+name",
    "الاسم العائلي",
    "اسم العائلة",
    "النسب",
    "اللقب",
)
_FULL_LABELS = (
    r"nom\s+et\s+pr[ée]noms?",
    r"pr[ée]noms?\s+et\s+nom",
    r"nom\s+complet",
    r"nom\s+du\s+titulaire",
    r"titulaire(?:\s+du\s+dipl[ôo]me)?",
    r"full\s+name",
    r"holder",
    r"candidat(?:e)?",
    "الاسم الكامل",
)
# Formulations administratives : le nom suit directement l'expression, avec ou sans « : ».
_INLINE_FULL_LABELS = (
    r"d[ée]livr[ée]e?\s+[àa]",
    r"d[ée]cern[ée]e?\s+[àa]",
    r"attribu[ée]e?\s+[àa]",
    r"[ée]tabli(?:e)?\s+au\s+nom\s+de",
    r"awarded\s+to",
    r"issued\s+to",
    r"conferred\s+(?:up)?on",
)
_BIRTH_LABELS = (
    r"date\s+de\s+naissance",
    r"n[ée]e?\s+le",
    r"birth\s+date",
    r"date\s+of\s+birth",
    r"dob",
    "تاريخ الميلاد",
    "تاريخ الازدياد",
)
_CIN_LABELS = (
    r"n[°ºo]\.?\s*(?:de\s+(?:la\s+)?)?cin",
    r"num[ée]ro\s+(?:de\s+(?:la\s+)?)?cin",
    r"cin(?:\s*(?:number|no\.?|n[°ºo]))?",
    r"national\s+id(?:\s+number)?",
    "رقم البطاقة الوطنية",
)
_ALL_LABELS = _FIRST_LABELS + _LAST_LABELS + _FULL_LABELS + _BIRTH_LABELS + _CIN_LABELS
_SEPARATOR = r"\s*(?:[:：]|\s[-–—]\s)\s*"
_TITLES = {
    "m",
    "mr",
    "mme",
    "mlle",
    "mrs",
    "ms",
    "miss",
    "monsieur",
    "madame",
    "mademoiselle",
    "dr",
    "pr",
    "السيد",
    "السيده",
}
_NAME_STOP = re.compile(
    r"(?i)\s*(?:[,;(]|\s(?:pour|n[ée]e?|titulaire|qui|au\s+titre|ayant|le\s+dipl|"
    r"en\s+qualit[ée]|en\s+date|le\s+\d+|on\s+\d+|for|born|who)\b).*$"
)


def _label_pattern(labels: tuple[str, ...]) -> str:
    return "(?:" + "|".join(labels) + ")"


def _clean_name(value: str) -> str | None:
    value = _NAME_STOP.sub("", value).strip(" .:-–—")
    tokens = [t for t in value.split() if t.casefold().strip(".") not in _TITLES]
    if not tokens or len(tokens) > 6:
        return None
    if any(char.isdigit() for char in "".join(tokens)):
        return None
    if not all(any(char.isalpha() for char in token) for token in tokens):
        return None
    return " ".join(tokens)


def _labelled_value(text: str | None, labels: tuple[str, ...]) -> str | None:
    """Valeur de la première ligne commençant par l'un des ``labels``.

    Le libellé doit être suivi d'un séparateur explicite (« : », « - ») ou d'un autre
    libellé bilingue (« Prénom / الاسم الشخصي Amina »). Sans cela la ligne est ignorée.
    """
    if not text:
        return None
    label = _label_pattern(labels)
    other = _label_pattern(_ALL_LABELS)
    pattern = re.compile(
        rf"^\s*{label}(?![\w])"
        rf"(?:(?:\s*[/／|]\s*{other}(?![\w]))+(?:{_SEPARATOR}|\s+)|{_SEPARATOR})"
        r"(?P<value>\S.*?)\s*$",
        re.IGNORECASE,
    )
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            return match.group("value").strip() or None
    return None


def _inline_full_name(text: str | None) -> str | None:
    """Nom introduit par une formulation administrative (« décerné à M. … »)."""
    if not text:
        return None
    pattern = re.compile(
        rf"(?<![\w]){_label_pattern(_INLINE_FULL_LABELS)}\s*[:：]?\s*(?P<value>\S.*)$",
        re.IGNORECASE,
    )
    for line in text.splitlines():
        match = pattern.search(line.strip())
        if match:
            name = _clean_name(match.group("value"))
            # Au moins prénom + nom : « délivré à Rabat » n'est pas un titulaire.
            if name and len(name.split()) >= 2:
                return name
    return None


def _local_identity(text: str | None) -> dict[str, str | None]:
    """Lit localement les champs d'identité explicitement étiquetés (jamais via Groq)."""
    first = _labelled_value(text, _FIRST_LABELS)
    last = _labelled_value(text, _LAST_LABELS)
    full = _labelled_value(text, _FULL_LABELS)
    first = _clean_name(first) if first else None
    last = _clean_name(last) if last else None
    full = (_clean_name(full) if full else None) or _inline_full_name(text)
    return {
        "first_name": first,
        "last_name": last,
        "full_name": full,
        "birth_date": _labelled_value(text, _BIRTH_LABELS),
        "cin_number": _labelled_value(text, _CIN_LABELS),
    }


# --------------------------------------------------------------------------- noms
_ARABIC_FOLD = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ـ": None}
)


def _normalized(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    folded = without_marks.translate(_ARABIC_FOLD).casefold()
    # Preserve Arabic and other Unicode letters instead of deleting them.
    return "".join(char if char.isalnum() else " " for char in folded).strip()


def _tokens(value: str | None) -> list[str]:
    return [t for t in _normalized(value or "").split() if t not in _TITLES]


def _joined_forms(tokens: list[str]) -> set[str]:
    """Concaténations possibles (ordre libre) : « Ben Ali » == « Benali »."""
    if len(tokens) > 5:
        return {"".join(sorted(tokens))}
    return {"".join(order) for order in permutations(tokens)}


def _name_matches(left: str | None, right: str | None) -> bool:
    """Identité équivalente malgré la casse, les accents, l'ordre, les espaces ou tirets,
    et les prénoms ou noms composés (« Amina Fatima Benali » ≈ « Amina Benali »)."""
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return False
    if set(a) == set(b) or _joined_forms(a) & _joined_forms(b):
        return True
    small, large = (set(a), set(b)) if len(set(a)) <= len(set(b)) else (set(b), set(a))
    return len(small) >= 2 and small <= large


def _names_are_ocr_close(left: str | None, right: str | None) -> bool:
    if not left or not right or _name_matches(left, right):
        return False
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens or len(left_tokens) != len(right_tokens):
        return False
    unmatched_left = left_tokens.copy()
    unmatched_right = right_tokens.copy()
    for token in left_tokens:
        if token in unmatched_right:
            unmatched_left.remove(token)
            unmatched_right.remove(token)
    if len(unmatched_left) != 1 or len(unmatched_right) != 1:
        return False
    return SequenceMatcher(None, unmatched_left[0], unmatched_right[0]).ratio() >= 0.8


def _shared_tokens(left: str, right: str) -> set[str]:
    return set(_tokens(left)) & set(_tokens(right))


def _mask_number(value: str | None) -> str:
    if not value:
        return _MASKED
    compact = re.sub(r"\s+", "", value)
    return f"****{compact[-4:]}" if len(compact) >= 4 else _MASKED


# --------------------------------------------------------------------------- années
_STOPWORDS = {"de", "du", "des", "la", "le", "les", "en", "et", "of", "in", "and", "the", "d", "l"}
_YEAR = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)")


def _significant(value: str) -> set[str]:
    return {t for t in _normalized(value).split() if len(t) > 2 and t not in _STOPWORDS}


def _diploma_entries(profile: ExtractedProfileOut, title: str | None) -> list[str]:
    """Entrées du CV qui décrivent le diplôme justifié (meilleur recouvrement d'intitulé)."""
    entries = [*profile.diplomas, *profile.education]
    if not title:
        return entries
    wanted = _significant(title)
    if not wanted:
        return entries
    scored = [(len(wanted & _significant(entry)) / len(wanted), entry) for entry in entries]
    best = max((score for score, _ in scored), default=0)
    if best < 0.5:
        return entries
    return [entry for score, entry in scored if score == best]


def _year_ranges(entries: list[str]) -> list[tuple[int, int]]:
    """Plage d'années de chaque entrée (« 2017-2019 » → (2017, 2019), « 2019 » → (2019, 2019))."""
    ranges: list[tuple[int, int]] = []
    for entry in entries:
        years = [int(value) for value in _YEAR.findall(entry)]
        if years:
            ranges.append((min(years), max(years)))
    return ranges


def _year_gap(profile: ExtractedProfileOut, title: str | None, year: int) -> tuple[int, int] | None:
    """(année retenue dans le CV, écart) ou None si l'année du justificatif est compatible.

    L'année est cherchée dans l'entrée du CV correspondant au diplôme justifié ; une
    année comprise dans la période de formation (« 2017-2019 ») est compatible.
    """
    ranges = _year_ranges(_diploma_entries(profile, title))
    if not ranges or any(low <= year <= high for low, high in ranges):
        return None
    reference = min((end for _, end in ranges), key=lambda end: abs(end - year))
    return reference, abs(reference - year)


# --------------------------------------------------------------------------- agent
class DocumentVerificationAgent:
    """Extrait les justificatifs (LLM pour les faits académiques) puis compare par du code.

    Barème : base 100 ; -50 par justificatif manquant, illisible ou vide ; -10 par
    champ non vérifiable ; noms presque identiques = lecture OCR incertaine (-10) ;
    identité CIN↔CV et titulaire du diplôme↔candidat : -30 si correspondance partielle,
    -50 sans correspondance ; intitulé du diplôme↔CV : -10 (partiel) ou -20 (aucun mot
    en commun) ; année divergente : -20 (< 5 ans) ou -35 (≥ 5 ans). Une information
    absente ou illisible est signalée en gravité « faible » et n'est jamais présentée
    comme une fraude. Le résultat est borné entre 0 et 100.
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def run(self, data: DocumentVerificationInput) -> DocumentVerificationOut:
        updates: dict[str, object] = {}
        if not data.diploma_text and not data.diploma_read_error and not data.diploma_missing:
            updates["diploma_read_error"] = "Document vide."
        if not data.cin_text and not data.cin_read_error and not data.cin_missing:
            updates["cin_read_error"] = "Document vide."
        data = data.model_copy(update=updates)
        known_identity = [
            data.cv_profile.declared_identity.first_name or "",
            data.cv_profile.declared_identity.last_name or "",
        ]
        diploma_identity = _local_identity(data.diploma_text)
        cin_identity = _local_identity(data.cin_text)
        diploma_private_values = [
            diploma_identity["first_name"] or "",
            diploma_identity["last_name"] or "",
            diploma_identity["full_name"] or "",
            " ".join(
                value
                for value in (diploma_identity["first_name"], diploma_identity["last_name"])
                if value
            ),
        ]
        safe_diploma = redact_personal_data(
            data.diploma_text or "", known_identity + diploma_private_values
        )
        input_data = (
            "<document_diplome_non_fiable>\n"
            f"{safe_diploma or '[document indisponible]'}\n"
            "</document_diplome_non_fiable>\n"
            "<document_cin>\n"
            "[Contenu confidentiel traité localement ; aucun texte de CIN transmis.]\n"
            "</document_cin>"
        )
        try:
            if data.diploma_text:
                facts = self._llm_client.generate_structured(_PROMPT, input_data, DiplomaFactsOut)
            else:  # rien à extraire : pas d'appel inutile au fournisseur
                facts = DiplomaFactsOut()
            extracted = VerificationExtractionOut(
                first_name=cin_identity["first_name"],
                last_name=cin_identity["last_name"],
                full_name=cin_identity["full_name"],
                birth_date=cin_identity["birth_date"],
                cin_number=cin_identity["cin_number"],
                diploma_holder_first_name=diploma_identity["first_name"],
                diploma_holder_last_name=diploma_identity["last_name"],
                diploma_holder_full_name=diploma_identity["full_name"],
                diploma_title=facts.diploma_title,
                institution=facts.institution,
                graduation_year=facts.graduation_year,
            )
        except (LLMError, ValueError, TypeError) as exc:
            logger.error("DocumentVerificationAgent échoué: %s", type(exc).__name__)
            raise DocumentVerificationAgentError(
                "L'extraction des justificatifs a échoué."
            ) from exc
        return self._compare(data, extracted)

    def _compare(
        self, data: DocumentVerificationInput, extracted: VerificationExtractionOut
    ) -> DocumentVerificationOut:
        inconsistencies: list[InconsistencyOut] = []
        compliance = 100.0
        holder_name = (
            " ".join(
                part
                for part in (
                    extracted.diploma_holder_first_name,
                    extracted.diploma_holder_last_name,
                )
                if part
            )
            or extracted.diploma_holder_full_name
            or ""
        )
        diploma_info = {
            "holder": holder_name,
            "title": extracted.diploma_title or "",
            "institution": extracted.institution or "",
            "graduation_year": str(extracted.graduation_year or ""),
        }
        cin_full = (
            " ".join(part for part in (extracted.first_name, extracted.last_name) if part)
            or extracted.full_name
            or ""
        )
        cin_info = {
            "first_name": extracted.first_name or "",
            "last_name": extracted.last_name or "",
            "full_name": extracted.full_name or "",
            "birth_date": _MASKED if extracted.birth_date else "",
            "cin_number": _mask_number(extracted.cin_number),
        }
        diploma_unavailable = bool(data.diploma_missing or data.diploma_read_error)
        cin_unavailable = bool(data.cin_missing or data.cin_read_error)
        for missing, read_error, field, label in (
            (data.diploma_missing, data.diploma_read_error, "diplome", "diplôme"),
            (data.cin_missing, data.cin_read_error, "CIN", "CIN"),
        ):
            if missing:
                inconsistencies.append(
                    InconsistencyOut(
                        field=field,
                        cv_value="Non vérifiable",
                        document_value="Document non déposé",
                        severity="low",
                        kind="missing_document",
                        explanation=(
                            f"Le justificatif {label} est manquant : vérification impossible, "
                            "ce qui ne constitue pas une preuve de fraude."
                        ),
                    )
                )
                compliance -= 50
            elif read_error:
                inconsistencies.append(
                    InconsistencyOut(
                        field=field,
                        cv_value="Non vérifiable",
                        document_value="Document illisible ou vide",
                        severity="low",
                        kind="unreadable",
                        explanation=(
                            f"Le document {label} n'a pas pu être lu : cela ne prouve aucune "
                            "fraude, une revue manuelle est nécessaire."
                        ),
                    )
                )
                compliance -= 50

        cv_identity = data.cv_profile.declared_identity
        cv_full = " ".join(part for part in (cv_identity.first_name, cv_identity.last_name) if part)
        # 1) Identité CIN ↔ CV
        if not cin_unavailable:
            compliance -= self._compare_cin(
                inconsistencies, cv_identity, extracted, cv_full, cin_full
            )

        # 2) Titulaire du diplôme ↔ identité du candidat, 3) intitulé, 4) année
        if not diploma_unavailable:
            compliance -= self._compare_holder(inconsistencies, holder_name, data, extracted)
            compliance -= self._compare_title(inconsistencies, data, extracted)
            compliance -= self._compare_year(inconsistencies, data, extracted)
        return DocumentVerificationOut(
            diploma_info=diploma_info,
            cin_info=cin_info,
            inconsistencies=inconsistencies,
            compliance_level=max(0, compliance),
            document_status={
                "diploma": self._status(
                    data.diploma_missing,
                    data.diploma_read_error,
                    inconsistencies,
                    {"titulaire du diplôme", "intitulé du diplôme", "année de diplôme"},
                ),
                "cin": self._status(
                    data.cin_missing,
                    data.cin_read_error,
                    inconsistencies,
                    {"prénom", "nom", "identité"},
                ),
            },
        )

    @staticmethod
    def _status(
        missing: bool,
        read_error: str | None,
        inconsistencies: list[InconsistencyOut],
        fields: set[str],
    ) -> DocumentStatus:
        if missing:
            return "manquant"
        if read_error:
            return "illisible"
        related = [item for item in inconsistencies if item.field in fields]
        if any(item.severity in {"medium", "high"} for item in related):
            return "incoherent"
        if related:
            return "non_verifiable"
        return "conforme"

    def _compare_cin(
        self,
        inconsistencies: list[InconsistencyOut],
        cv_identity,
        extracted: VerificationExtractionOut,
        cv_full: str,
        cin_full: str,
    ) -> float:
        # Identité globale équivalente (ordre inversé, nom composé…) : aucune alerte.
        if cv_full and cin_full and _name_matches(cv_full, cin_full):
            return 0.0
        if not (extracted.first_name or extracted.last_name) and extracted.full_name:
            # CIN au format « Nom et prénom : … » : comparaison sur l'identité complète.
            return self._compare_full(inconsistencies, "identité", cv_full, extracted.full_name)
        penalty = 0.0
        for field, cv_value, document_value in (
            ("prénom", cv_identity.first_name, extracted.first_name),
            ("nom", cv_identity.last_name, extracted.last_name),
        ):
            if not cv_value or not document_value:
                inconsistencies.append(self._missing(field, cv_value, document_value, "CIN ou CV"))
                penalty += 10
            elif _names_are_ocr_close(cv_value, document_value):
                inconsistencies.append(self._ocr_close(field, cv_value, document_value))
                penalty += 10
            elif not _name_matches(cv_value, document_value):
                shared = _shared_tokens(cv_value, document_value)
                severity = "medium" if shared else "high"
                inconsistencies.append(
                    InconsistencyOut(
                        field=field,
                        cv_value=cv_value,
                        document_value=document_value,
                        severity=severity,
                        kind="identity",
                        explanation=(
                            f"Le {field} lu sur la CIN diffère de celui déclaré dans le CV"
                            + (" (correspondance partielle)." if shared else ".")
                        ),
                    )
                )
                penalty += 30 if severity == "medium" else 50
        return penalty

    def _compare_full(
        self, inconsistencies: list[InconsistencyOut], field: str, cv_full: str, document: str
    ) -> float:
        if not cv_full or not document:
            inconsistencies.append(self._missing(field, cv_full, document, "CIN ou CV"))
            return 10
        if _name_matches(cv_full, document):
            return 0
        if _names_are_ocr_close(cv_full, document):
            inconsistencies.append(self._ocr_close(field, cv_full, document))
            return 10
        shared = _shared_tokens(cv_full, document)
        severity = "medium" if shared else "high"
        inconsistencies.append(
            InconsistencyOut(
                field=field,
                cv_value=cv_full,
                document_value=document,
                severity=severity,
                kind="identity",
                explanation="L'identité lue sur la CIN diffère de celle déclarée dans le CV"
                + (" (correspondance partielle)." if shared else "."),
            )
        )
        return 30 if shared else 50

    @staticmethod
    def _ocr_close(field: str, cv_value: str, document_value: str) -> InconsistencyOut:
        return InconsistencyOut(
            field=field,
            cv_value=cv_value,
            document_value=document_value,
            severity="low",
            kind="unreadable",
            explanation=(
                f"Le {field} lu sur la CIN est proche mais différent du CV ; "
                "une erreur OCR est possible. Vérification manuelle requise, "
                "sans conclure à une fraude."
            ),
        )

    @staticmethod
    def _compare_holder(
        inconsistencies: list[InconsistencyOut],
        holder_name: str,
        data: DocumentVerificationInput,
        extracted: VerificationExtractionOut,
    ) -> float:
        identity = data.cv_profile.declared_identity
        reference = " ".join(part for part in (identity.first_name, identity.last_name) if part)
        reference = reference or " ".join(
            part for part in (extracted.first_name, extracted.last_name) if part
        )
        if not holder_name or not reference:
            inconsistencies.append(
                InconsistencyOut(
                    field="titulaire du diplôme",
                    cv_value=reference or "Non renseigné",
                    document_value=holder_name or "Non renseigné",
                    severity="low",
                    kind="missing",
                    explanation=(
                        "Titulaire du diplôme ou identité du candidat non lisible : "
                        "vérification impossible (absence d'information, pas une preuve de fraude)."
                    ),
                )
            )
            return 10
        if _name_matches(holder_name, reference):
            return 0
        if _names_are_ocr_close(holder_name, reference):
            inconsistencies.append(
                InconsistencyOut(
                    field="titulaire du diplôme",
                    cv_value=reference,
                    document_value=holder_name,
                    severity="low",
                    kind="unreadable",
                    explanation=(
                        "Le nom du titulaire est proche mais différent de l'identité du candidat ; "
                        "une erreur OCR est possible. Vérification manuelle requise, "
                        "sans conclure à une fraude."
                    ),
                )
            )
            return 10
        shared = _shared_tokens(holder_name, reference)
        severity = "medium" if shared else "high"
        inconsistencies.append(
            InconsistencyOut(
                field="titulaire du diplôme",
                cv_value=reference,
                document_value=holder_name,
                severity=severity,
                kind="diploma_holder",
                explanation=(
                    "Le nom du titulaire du diplôme ne correspond pas au candidat : "
                    "le diplôme pourrait appartenir à une autre personne (à confirmer)."
                    if not shared
                    else "Le nom du titulaire du diplôme ne correspond que partiellement."
                ),
            )
        )
        return 30 if shared else 50

    @staticmethod
    def _compare_title(
        inconsistencies: list[InconsistencyOut],
        data: DocumentVerificationInput,
        extracted: VerificationExtractionOut,
    ) -> float:
        entries = [*data.cv_profile.diplomas, *data.cv_profile.education]
        title = extracted.diploma_title
        if not title or not entries:
            inconsistencies.append(
                InconsistencyOut(
                    field="intitulé du diplôme",
                    cv_value="; ".join(entries[:2]) or "Non renseigné",
                    document_value=title or "Non renseigné",
                    severity="low",
                    kind="missing",
                    explanation="Intitulé non lisible ou absent du CV : comparaison impossible.",
                )
            )
            return 10
        wanted = _significant(title)
        best = (
            max((len(wanted & _significant(entry)) / len(wanted) for entry in entries), default=0)
            if wanted
            else 1
        )
        if best >= 0.5:
            return 0
        severity, penalty = ("low", 10) if best > 0 else ("medium", 20)
        inconsistencies.append(
            InconsistencyOut(
                field="intitulé du diplôme",
                cv_value="; ".join(entries[:2]),
                document_value=title,
                severity=severity,
                kind="diploma_title",
                explanation=(
                    "Intitulé du diplôme partiellement cohérent avec le CV."
                    if best > 0
                    else "Aucun mot significatif de l'intitulé du diplôme ne figure dans le CV."
                ),
            )
        )
        return penalty

    @classmethod
    def _compare_year(
        cls,
        inconsistencies: list[InconsistencyOut],
        data: DocumentVerificationInput,
        extracted: VerificationExtractionOut,
    ) -> float:
        year = extracted.graduation_year
        cv_ranges = _year_ranges(_diploma_entries(data.cv_profile, extracted.diploma_title))
        if year is None or not cv_ranges:
            cv_years = ", ".join(
                str(low) if low == high else f"{low}-{high}" for low, high in cv_ranges
            )
            inconsistencies.append(
                cls._missing("année de diplôme", cv_years, year, "diplôme ou CV")
            )
            return 10
        result = _year_gap(data.cv_profile, extracted.diploma_title, year)
        if result is None:
            return 0
        cv_year, gap = result
        severity = "high" if gap >= 5 else "medium"
        inconsistencies.append(
            InconsistencyOut(
                field="année de diplôme",
                cv_value=str(cv_year),
                document_value=str(year),
                severity=severity,
                kind="year",
                explanation=(
                    f"Écart de {gap} an(s) entre l'année du diplôme indiquée dans le CV "
                    "et celle du justificatif."
                ),
            )
        )
        return 35 if severity == "high" else 20

    @staticmethod
    def _missing(
        field: str, cv_value: object, document_value: object, source: str = "document"
    ) -> InconsistencyOut:
        return InconsistencyOut(
            field=field,
            cv_value="Non renseigné" if not cv_value else str(cv_value),
            document_value="Non renseigné" if not document_value else str(document_value),
            severity="low",
            kind="missing",
            explanation=(
                f"Information absente ou illisible ({source}) : vérification impossible, "
                "ce qui ne constitue pas une preuve de fraude."
            ),
        )
