import os

import pytest

from app.agents.cv_extraction import CVExtractionAgent, CVExtractionInput
from app.agents.document_verification import (
    DocumentVerificationAgent,
    DocumentVerificationInput,
)
from app.agents.job_requirement import JobRequirementAgent, JobRequirementInput
from app.agents.matching import MatchingAgent, MatchingInput
from app.agents.report import ReportAgent, ReportInput
from app.config import get_settings
from app.services.llm import LLMClient

pytestmark = pytest.mark.integration


def _require_real_provider() -> None:
    if os.getenv("RUN_REAL_LLM_TESTS") != "1":
        pytest.skip("Set RUN_REAL_LLM_TESTS=1 to run real LLM tests (Groq or Gemini).")
    settings = get_settings()
    if settings.llm_provider.casefold() not in {"groq", "gemini"}:
        pytest.fail("These integration tests are restricted to Groq or Gemini.")
    from app.services.llm import resolve_provider

    if not resolve_provider().api_key:
        pytest.skip("Set the active provider API key in the environment or local .env file.")


def test_all_agents_use_the_configured_real_provider() -> None:
    _require_real_provider()
    client = LLMClient()
    requirements = JobRequirementAgent(client).run(
        JobRequirementInput(
            title="Python Backend Engineer",
            description="Build APIs with Python and FastAPI. Use PostgreSQL. English required.",
            required_skills=["Python", "FastAPI"],
            languages=["English"],
        )
    )
    profile = CVExtractionAgent(client).run(
        CVExtractionInput(
            cv_text=(
                "Alex Martin. Python backend engineer. "
                "Education: Master in Computer Science, 2021. "
                "Skills: Python, FastAPI, PostgreSQL. English."
            )
        )
    )
    verification = DocumentVerificationAgent(client).run(
        DocumentVerificationInput(
            diploma_text=(
                "Fictional diploma. Holder: Alex Martin. "
                "Title: Master in Computer Science. Graduation year: 2021."
            ),
            cin_text=(
                "Fictional identity document. First name: Alex. Last name: Martin. "
                "Fictional reference: TEST-CIN-00000."
            ),
            cv_profile=profile,
        )
    )
    matching = MatchingAgent(client).run(
        MatchingInput(
            requirements=requirements,
            profile=profile,
            document_verification=verification,
        )
    )
    report = ReportAgent(client).run(
        ReportInput(
            requirements=requirements,
            profile=profile,
            document_verification=verification,
            matching=matching,
        )
    )
    assert report.criteria
    assert 0 <= matching.global_score <= 100


class _NetworkSpy:
    """Transport transparent : appelle le vrai httpx.post et note chaque réponse réelle."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def __call__(self, url: str, **kwargs):
        import httpx

        response = httpx.post(url, **kwargs)
        self.calls.append((httpx.URL(url).host, response.status_code))
        return response


def test_real_provider_is_reached_over_the_network_and_returns_valid_json() -> None:
    _require_real_provider()
    from app.agents.job_requirement import JobRequirementAgent, JobRequirementInput
    from app.services.llm import resolve_provider

    provider = resolve_provider()
    spy = _NetworkSpy()
    out = JobRequirementAgent(LLMClient(http_post=spy)).run(
        JobRequirementInput(
            title="Data Analyst",
            description="Analyse de données avec SQL et Power BI, 2 ans d'expérience.",
            required_skills=["SQL"],
        )
    )
    expected_host = (
        "generativelanguage.googleapis.com" if provider.name == "gemini" else ("api.groq.com")
    )
    assert spy.calls and all(host == expected_host for host, _ in spy.calls)
    assert spy.calls[-1][1] == 200  # réponse HTTP réelle du fournisseur actif
    assert out.required_skills[0] == "SQL"  # JSON réel validé par le schéma Pydantic


def test_real_provider_rejects_an_invalid_key_with_an_explicit_error(monkeypatch) -> None:
    _require_real_provider()
    from app.services.llm import LLMError, resolve_provider

    variable = resolve_provider().key_variable
    fake_key = "invalid-key-for-integration-test"
    monkeypatch.setenv(variable, fake_key)
    get_settings.cache_clear()
    spy = _NetworkSpy()
    try:
        with pytest.raises(LLMError) as raised:
            LLMClient(http_post=spy).generate_structured(
                "Réponds en JSON.", "test", JobRequirementInput
            )
    finally:
        get_settings.cache_clear()
    assert spy.calls and spy.calls[0][1] in {400, 401, 403}  # rejet réel, sans nouvelle tentative
    assert len(spy.calls) == 1
    assert fake_key not in str(raised.value)
