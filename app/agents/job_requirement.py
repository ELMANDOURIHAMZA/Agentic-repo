import logging
import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.agents.normalization import fold, mentions, normalize_skills
from app.schemas.agent_outputs import StructuredRequirementsOut
from app.services.llm import LLMClient, LLMError

logger = logging.getLogger(__name__)
_PROMPT = (Path(__file__).parent / "prompts" / "job_requirement_agent.txt").read_text(
    encoding="utf-8"
)


class JobRequirementInput(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    description: str = Field(default="", max_length=10000)
    required_degree: str = Field(default="", max_length=300)
    minimum_experience_years: float | None = Field(default=None, ge=0, le=80)
    required_skills: list[str] = Field(default_factory=list, max_length=100)
    preferred_skills: list[str] = Field(default_factory=list, max_length=100)
    required_certifications: list[str] = Field(default_factory=list, max_length=50)
    languages: list[str] = Field(default_factory=list, max_length=30)
    other_requirements: str = Field(default="", max_length=5000)


class JobRequirementAgentError(RuntimeError):
    """Erreur explicite de l'agent de structuration des exigences."""


class JobRequirementAgent:
    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def run(self, data: JobRequirementInput) -> StructuredRequirementsOut:
        payload = data.model_dump(mode="json")
        input_data = f"<donnees_offre>\n{payload}\n</donnees_offre>"
        try:
            result = self._llm_client.generate_structured(
                _PROMPT, input_data, StructuredRequirementsOut
            )
            return self._preserve_structured_fields(data, result)
        except (LLMError, ValueError, TypeError) as exc:
            logger.error("JobRequirementAgent échoué: %s", type(exc).__name__)
            raise JobRequirementAgentError("La structuration des exigences a échoué.") from exc

    @staticmethod
    def _preserve_structured_fields(
        data: JobRequirementInput, result: StructuredRequirementsOut
    ) -> StructuredRequirementsOut:
        """Saisie de l'administrateur prioritaire ; complétion du LLM seulement si ancrée.

        Un élément ajouté par le LLM pour un champ laissé vide n'est conservé que s'il
        apparaît dans le texte libre de l'offre (titre, description, autres exigences) :
        le LLM ne peut pas inventer d'exigence.
        """
        values = result.model_dump()
        free_text = " ".join((data.title, data.description, data.other_requirements))
        if data.required_degree.strip():
            values["required_degree"] = data.required_degree.strip()
        elif values["required_degree"] and not _degree_is_grounded(
            values["required_degree"], free_text
        ):
            logger.warning("Diplôme proposé par le LLM absent de l'offre : ignoré.")
            values["required_degree"] = ""
        admin_years = data.minimum_experience_years
        if admin_years:
            values["minimum_experience_years"] = admin_years
        elif values["minimum_experience_years"] not in _years_in(free_text):
            values["minimum_experience_years"] = admin_years or 0
        for field in (
            "required_skills",
            "preferred_skills",
            "required_certifications",
            "languages",
        ):
            source = getattr(data, field)
            if source:
                values[field] = normalize_skills(source) if "skills" in field else source
            else:
                grounded = [item for item in values[field] if mentions(free_text, item)]
                if len(grounded) != len(values[field]):
                    logger.warning("Exigence(s) proposée(s) par le LLM absente(s) de l'offre.")
                values[field] = normalize_skills(grounded) if "skills" in field else grounded
        if data.other_requirements.strip():
            values["other_requirements"] = data.other_requirements.strip()
        return StructuredRequirementsOut.model_validate(values)


_YEARS = re.compile(r"(\d{1,2})\s*(?:\+\s*)?(?:ans?|ann[ée]es?|years?|yrs?)\b", re.IGNORECASE)


def _years_in(text: str) -> set[float]:
    """Nombres d'années explicitement écrits dans l'offre (« 3 ans », « 5+ years »)."""
    return {float(value) for value in _YEARS.findall(text)}


def _degree_is_grounded(degree: str, text: str) -> bool:
    words = {word for word in fold(degree).split() if len(word) > 2}
    return bool(words) and len(words & set(fold(text).split())) / len(words) >= 0.5
