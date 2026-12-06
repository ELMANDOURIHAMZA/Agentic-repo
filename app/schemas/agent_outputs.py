from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Severity = Literal["low", "medium", "high"]
InconsistencyKind = Literal[
    "identity",  # nom/prénom CIN ≠ CV
    "diploma_holder",  # titulaire du diplôme ≠ identité du candidat
    "diploma_title",  # intitulé du diplôme ≠ CV
    "year",  # année contradictoire
    "institution",  # établissement absent du CV
    "missing",  # information absente (pas une preuve de fraude)
    "unreadable",  # document illisible ou extraction incertaine (pas une preuve de fraude)
    "missing_document",  # justificatif non déposé (pas une preuve de fraude)
]
# Statut de chaque justificatif après vérification (Agent 3).
DocumentStatus = Literal["conforme", "incoherent", "illisible", "non_verifiable", "manquant"]
GenerationMode = Literal["llm", "llm_corrected", "deterministic_fallback"]


def _clean_list(values: list[str]) -> list[str]:
    cleaned = [" ".join(value.split()) for value in values]
    return list(dict.fromkeys(value for value in cleaned if value))


class StructuredRequirementsOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    required_degree: str = Field(default="", max_length=300)
    minimum_experience_years: float = Field(default=0, ge=0, le=80)
    required_skills: list[str] = Field(default_factory=list, max_length=100)
    preferred_skills: list[str] = Field(default_factory=list, max_length=100)
    required_certifications: list[str] = Field(default_factory=list, max_length=50)
    languages: list[str] = Field(default_factory=list, max_length=30)
    other_requirements: str = Field(default="", max_length=5000)

    @field_validator("required_skills", "preferred_skills", "required_certifications", "languages")
    @classmethod
    def clean_lists(cls, values: list[str]) -> list[str]:
        if any(len(value) > 100 for value in values):
            raise ValueError("Chaque élément doit contenir au plus 100 caractères.")
        return _clean_list(values)


class ExperienceOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: str = Field(min_length=1, max_length=200)
    employer: str = Field(min_length=1, max_length=200)
    duration_months: int | None = Field(default=None, ge=0, le=960)
    # Période recopiée telle qu'écrite dans le CV (ex. « 03/2019 – 06/2022 »).
    # Elle est relue et datée par du code déterministe (app/agents/experience.py).
    period_text: str | None = Field(default=None, max_length=120)
    start_date: date | None = None
    end_date: date | None = None
    is_current: bool = False

    @model_validator(mode="after")
    def validate_period(self) -> "ExperienceOut":
        if self.is_current and self.end_date is not None:
            raise ValueError("Une expérience en cours ne peut pas avoir de date de fin.")
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("La date de fin ne peut pas précéder la date de début.")
        return self


class ProjectOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)
    technologies: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("technologies")
    @classmethod
    def clean_technologies(cls, values: list[str]) -> list[str]:
        return _clean_list(values)


class DeclaredIdentityOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    birth_date: date | None = None


class ExtractedProfileOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    education: list[str] = Field(default_factory=list, max_length=50)
    diplomas: list[str] = Field(default_factory=list, max_length=50)
    experiences: list[ExperienceOut] = Field(default_factory=list, max_length=50)
    projects: list[ProjectOut] = Field(default_factory=list, max_length=50)
    skills: list[str] = Field(default_factory=list, max_length=100)
    certifications: list[str] = Field(default_factory=list, max_length=50)
    professional_contributions: list[str] = Field(default_factory=list, max_length=50)
    languages: list[str] = Field(default_factory=list, max_length=30)
    declared_identity: DeclaredIdentityOut = Field(default_factory=DeclaredIdentityOut)

    @field_validator(
        "education",
        "diplomas",
        "skills",
        "certifications",
        "professional_contributions",
        "languages",
    )
    @classmethod
    def clean_lists(cls, values: list[str]) -> list[str]:
        if any(len(value) > 200 for value in values):
            raise ValueError("Chaque élément doit contenir au plus 200 caractères.")
        return _clean_list(values)


class InconsistencyOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field: str = Field(min_length=1, max_length=100)
    cv_value: str = Field(max_length=500)
    document_value: str = Field(max_length=500)
    severity: Severity
    kind: InconsistencyKind = "identity"
    explanation: str = Field(default="", max_length=500)


class DocumentVerificationOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diploma_info: dict[str, str] = Field(default_factory=dict, max_length=30)
    cin_info: dict[str, str] = Field(default_factory=dict, max_length=30)
    inconsistencies: list[InconsistencyOut] = Field(default_factory=list, max_length=100)
    compliance_level: float = Field(ge=0, le=100)
    document_status: dict[str, DocumentStatus] = Field(default_factory=dict, max_length=5)


class MatchingCriterionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    score: float = Field(ge=0, le=100)
    weight: float = Field(ge=0, le=100)
    justification: str = Field(min_length=1, max_length=1000)
    evidence: list[str] = Field(default_factory=list, max_length=50)


class MatchingOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    global_score: float = Field(ge=0, le=100)
    criteria: list[MatchingCriterionOut] = Field(default_factory=list, max_length=50)
    matching_skills: list[str] = Field(default_factory=list, max_length=100)
    missing_skills: list[str] = Field(default_factory=list, max_length=100)
    matching_certifications: list[str] = Field(default_factory=list, max_length=50)
    missing_certifications: list[str] = Field(default_factory=list, max_length=50)
    # Listes séparées : « matching_skills »/« missing_skills » ne concernent que les
    # compétences OBLIGATOIRES ; souhaitées et langues sont distinguées.
    partial_skills: list[str] = Field(default_factory=list, max_length=100)
    matching_preferred_skills: list[str] = Field(default_factory=list, max_length=100)
    missing_preferred_skills: list[str] = Field(default_factory=list, max_length=100)
    matching_languages: list[str] = Field(default_factory=list, max_length=30)
    missing_languages: list[str] = Field(default_factory=list, max_length=30)
    not_verifiable: list[str] = Field(default_factory=list, max_length=100)
    review_required: bool = False
    review_reasons: list[str] = Field(default_factory=list, max_length=20)
    score_cap: float | None = Field(default=None, ge=0, le=100)
    uncapped_score: float | None = Field(default=None, ge=0, le=100)
    reference_date: date | None = None

    @field_validator(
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
    @classmethod
    def clean_lists(cls, values: list[str]) -> list[str]:
        if any(len(value) > 200 for value in values):
            raise ValueError("Chaque compétence doit contenir au plus 200 caractères.")
        return _clean_list(values)


class ReportOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class Criterion(BaseModel):
        model_config = ConfigDict(extra="forbid")

        name: str = Field(min_length=1, max_length=100)
        score: float = Field(ge=0, le=100)
        weight: float = Field(ge=0, le=100)
        justification: str = Field(min_length=1, max_length=1000)
        evidence: list[str] = Field(default_factory=list, max_length=50)

    strengths: list[str] = Field(default_factory=list, max_length=50)
    gaps: list[str] = Field(default_factory=list, max_length=50)
    inconsistencies: list[str] = Field(default_factory=list, max_length=50)
    criteria: list[Criterion] = Field(default_factory=list, max_length=50)
    conclusion: str = Field(min_length=1, max_length=2000)
    human_decision_reminder: str = Field(
        default="La décision finale appartient à un humain.",
        min_length=1,
        max_length=300,
    )
    generation_mode: GenerationMode = "llm"
    validation_notes: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("strengths", "gaps", "inconsistencies")
    @classmethod
    def clean_lists(cls, values: list[str]) -> list[str]:
        if any(len(value) > 500 for value in values):
            raise ValueError("Chaque élément doit contenir au plus 500 caractères.")
        return _clean_list(values)
