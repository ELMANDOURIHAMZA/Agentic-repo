"""Cas limites de conformité : expérience, Agent 3, plafonds, statuts, timeouts, stockage."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
from sqlalchemy import select

from app.agents.document_verification import (
    _LAST_LABELS,
    DocumentVerificationAgent,
    DocumentVerificationInput,
    _inline_full_name,
    _labelled_value,
    _name_matches,
)
from app.agents.experience import parse_period, period_appears_in, summarize_experience
from app.agents.job_requirement import JobRequirementAgent, JobRequirementInput
from app.agents.matching import MatchingAgent, MatchingInput
from app.db import SessionLocal
from app.models import AnalysisResult, Application, ApplicationStatus, DocumentVerification, User
from app.models.status_event import ApplicationStatusEvent
from app.orchestration.workflow import ApplicationWorkflow, WorkflowError
from app.schemas.agent_outputs import (
    DeclaredIdentityOut,
    DocumentVerificationOut,
    ExperienceOut,
    ExtractedProfileOut,
    InconsistencyOut,
    StructuredRequirementsOut,
)
from app.seed import seed_demo
from app.services.application_state import InvalidTransitionError, transition
from app.services.document_reader import resolve_upload_path, to_stored_path
from app.services.llm import LLMClient, LLMError
from tests.llm_fakes import FakeLLM, between

AS_OF = date(2026, 12, 4)
PASSWORD = "StrongPassword!123"


# --------------------------------------------------------------------------- expérience
@pytest.mark.parametrize(
    ("text", "months"),
    [
        ("03/2019 – 06/2022", 40),
        ("Mars 2019 - Juin 2022", 40),
        ("March 2019 – June 2022", 40),
        ("2019-03 → 2022-06", 40),
        ("01/03/2019 - 30/06/2022", 40),
        ("2019 – 2022", 26),  # précision année : durée minimale certaine
        ("2021", None),  # date isolée : non vérifiable
        ("", None),
    ],
)
def test_period_formats(text: str, months: int | None) -> None:
    period = parse_period(text, AS_OF)
    assert (period.months if period else None) == months


def test_ongoing_period_is_bounded_by_reference_date() -> None:
    for text in ("01/2025 – Présent", "Depuis janvier 2025", "2025-01 - aujourd'hui"):
        period = parse_period(text, AS_OF)
        assert period is not None and period.ongoing and period.months == 24


def test_overlapping_periods_are_merged_not_double_counted() -> None:
    profile = ExtractedProfileOut(
        experiences=[
            ExperienceOut(position="A", employer="X", period_text="01/2020 - 12/2021"),
            ExperienceOut(position="B", employer="Y", period_text="06/2021 - 12/2022"),
        ]
    )
    summary = summarize_experience(profile, AS_OF)
    assert summary.months == 36  # 01/2020 → 12/2022, chevauchement compté une fois
    assert len(summary.lines) == 2


def test_undated_durations_are_a_conservative_lower_bound() -> None:
    profile = ExtractedProfileOut(
        experiences=[
            ExperienceOut(position="A", employer="X", period_text="01/2020 - 12/2020"),
            ExperienceOut(position="B", employer="Y", duration_months=30),
        ]
    )
    summary = summarize_experience(profile, AS_OF)
    assert summary.months == 30 and summary.has_unverified_period


def test_period_text_must_appear_in_cv() -> None:
    assert period_appears_in("03/2019 – 06/2022", "Développeur 03/2019-06/2022 chez X")
    assert not period_appears_in("01/2015 – 06/2022", "Développeur 03/2019-06/2022 chez X")


# --------------------------------------------------------------------------- Agent 3
@pytest.mark.parametrize(
    "text",
    [
        "Nom de l'établissement : Université Atlas",
        "Nombre d'heures : 120",
        "Nomination : 2020",
    ],
)
def test_last_name_label_needs_word_boundary(text: str) -> None:
    assert _labelled_value(text, _LAST_LABELS) is None


def test_last_name_label_is_read_with_explicit_separator() -> None:
    assert _labelled_value("Nom : Benali", _LAST_LABELS) == "Benali"


def test_inline_full_name_requires_two_tokens() -> None:
    assert _inline_full_name("Diplôme délivré à Amina Benali le 01/07/2020") is not None
    assert _inline_full_name("Diplôme délivré à Rabat") is None


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("Amina Benali", "Benali Amina", True),
        ("Amina Ben Ali", "Amina Benali", True),
        ("Amina Benali", "Karim Benali", False),
    ],
)
def test_name_matching(left: str, right: str, expected: bool) -> None:
    assert _name_matches(left, right) is expected


PROFILE = ExtractedProfileOut(
    education=["Master en informatique, Université Atlas, 2018-2020"],
    diplomas=["Master en informatique"],
    declared_identity=DeclaredIdentityOut(first_name="Amina", last_name="Benali"),
)


def _verify(diploma_text: str | None, cin_text: str | None, **kwargs: Any):
    facts = {
        "diploma_title": "Master en informatique",
        "institution": "Université Atlas",
        "graduation_year": kwargs.pop("year", 2020),
    }
    fake = FakeLLM({"DiplomaFactsOut": lambda _r: facts})
    data = DocumentVerificationInput(
        diploma_text=diploma_text, cin_text=cin_text, cv_profile=PROFILE, **kwargs
    )
    return DocumentVerificationAgent(LLMClient(transport=fake)).run(data), fake


DIPLOMA = "Prénom : Amina\nNom : Benali\nMaster en informatique\nUniversité Atlas\n2020"
CIN = "Prénom : Amina\nNom : Benali\nN° CIN : ZZ123456"


def test_year_inside_training_range_is_not_an_inconsistency(llm_env) -> None:
    result, _ = _verify(DIPLOMA.replace("2020", "2019"), CIN, year=2019)
    assert "year" not in {item.kind for item in result.inconsistencies}


def test_missing_document_is_distinct_from_unreadable(llm_env) -> None:
    result, fake = _verify(None, CIN, diploma_missing=True)
    assert result.document_status["diploma"] == "manquant"
    assert any(item.kind == "missing_document" for item in result.inconsistencies)
    assert not any(name == "DiplomaFactsOut" for name, *_ in fake.calls)  # aucun appel LLM


def test_unreadable_cin_is_flagged_not_failing(llm_env) -> None:
    result, _ = _verify(DIPLOMA, None, cin_read_error="OCR impossible")
    assert result.document_status["cin"] == "illisible"
    assert result.document_status["diploma"] == "conforme"


# --------------------------------------------------------------------------- Agent 4
REQS = StructuredRequirementsOut(
    required_degree="Master",
    minimum_experience_years=2,
    required_skills=["Python"],
)
CV = ExtractedProfileOut(
    skills=["Python"],
    diplomas=["Master en informatique"],
    experiences=[ExperienceOut(position="Dev", employer="X", period_text="01/2019 - 12/2022")],
)


def _match(verification: DocumentVerificationOut, semantic=None):
    def all_match(request: dict[str, Any]) -> dict[str, Any]:
        reqs = StructuredRequirementsOut.model_validate_json(between(request["input"], "exigences"))
        from app.agents.matching import expected_criteria_ids

        return {
            "criteria": [
                {
                    "name": identifier,
                    "verdict": "match",
                    "justification": "x",
                    "evidence": ["Master en informatique" if identifier == "degree" else "Python"],
                }
                for identifier in expected_criteria_ids(reqs)
            ]
        }

    fake = FakeLLM({"SemanticEvaluationOut": semantic or all_match})
    return MatchingAgent(LLMClient(transport=fake)).run(
        MatchingInput(
            requirements=REQS,
            profile=CV,
            document_verification=verification,
            reference_date=AS_OF,
        )
    )


def test_irrelevant_evidence_is_downgraded(llm_env) -> None:
    def wrong_evidence(request: dict[str, Any]) -> dict[str, Any]:
        return {
            "criteria": [
                {
                    "name": "degree",
                    "verdict": "match",
                    "justification": "x",
                    "evidence": ["Master en informatique"],
                },
                {
                    "name": "required_skill:Python",
                    "verdict": "match",
                    "justification": "x",
                    "evidence": ["Master en informatique"],  # présent mais sans rapport
                },
            ]
        }

    out = _match(DocumentVerificationOut(compliance_level=100), wrong_evidence)
    assert "Python" in out.missing_skills


def test_degree_doubt_caps_degree_criterion(llm_env) -> None:
    verification = DocumentVerificationOut(
        compliance_level=80,
        inconsistencies=[
            InconsistencyOut(
                kind="year",
                field="annee",
                cv_value="2020",
                document_value="2023",
                severity="medium",
            )
        ],
    )
    degree = next(c for c in _match(verification).criteria if c.name == "degree")
    assert degree.score <= 50


def test_identity_contradiction_caps_global_score_and_requires_review(llm_env) -> None:
    verification = DocumentVerificationOut(
        compliance_level=50,
        inconsistencies=[
            InconsistencyOut(
                kind="diploma_holder",
                cv_value="Amina Benali",
                document_value="Autre",
                field="titulaire",
                severity="high",
                explanation="Le diplôme semble appartenir à une autre personne.",
            )
        ],
    )
    out = _match(verification)
    assert out.global_score <= 40 and out.score_cap == 40
    assert out.uncapped_score is not None and out.uncapped_score > out.global_score
    assert out.review_required and out.review_reasons
    degree = next(c for c in out.criteria if c.name == "degree")
    assert degree.score == 0


# --------------------------------------------------------------------------- Agent 1
def test_llm_requirement_absent_from_offer_is_dropped(llm_env) -> None:
    fake = FakeLLM(
        {
            "StructuredRequirementsOut": lambda _r: {
                "required_degree": "Doctorat en physique",
                "minimum_experience_years": 7,
                "required_skills": ["Python", "Kubernetes"],
            }
        }
    )
    out = JobRequirementAgent(LLMClient(transport=fake)).run(
        JobRequirementInput(title="Développeur", description="Poste Python, 3 ans requis.")
    )
    assert out.required_skills == ["Python"]
    assert out.required_degree in ("", None)
    assert out.minimum_experience_years == 0


def test_admin_fields_take_priority_over_llm(llm_env) -> None:
    fake = FakeLLM(
        {
            "StructuredRequirementsOut": lambda _r: {
                "required_skills": ["Java"],
                "required_degree": "BTS",
            }
        }
    )
    out = JobRequirementAgent(LLMClient(transport=fake)).run(
        JobRequirementInput(
            title="Dev",
            description="Poste de développement logiciel.",
            required_degree="Master",
            required_skills=["Python"],
        )
    )
    assert out.required_skills == ["Python"] and out.required_degree == "Master"


# --------------------------------------------------------------------------- LLM timeout
def test_timeout_is_retried_then_succeeds(llm_env) -> None:
    attempts = {"n": 0}

    def flaky(provider: str, request: dict[str, Any], timeout: float) -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("lent")
        return json.dumps({})

    out = LLMClient(transport=flaky, sleep=lambda _s: None).generate_structured(
        "p", "x", StructuredRequirementsOut
    )
    assert attempts["n"] == 2 and out.required_skills == []


def test_persistent_timeout_ends_in_explicit_error(llm_env) -> None:
    def slow(provider: str, request: dict[str, Any], timeout: float) -> Any:
        raise httpx.ReadTimeout("lent")

    with pytest.raises(LLMError, match="Délai"):
        LLMClient(transport=slow, sleep=lambda _s: None).generate_structured(
            "p", "x", StructuredRequirementsOut
        )


# --------------------------------------------------------------------------- workflow
@pytest.fixture
def demo(llm_env) -> dict[str, int]:
    with SessionLocal() as db:
        seed_demo(db, PASSWORD)
        rows = db.execute(
            select(User.email, Application.id).join(
                Application, Application.candidate_id == User.id
            )
        ).all()
    return {email.removesuffix("@example.test"): app_id for email, app_id in rows}


def _events(app_id: int) -> list[tuple[str | None, str]]:
    with SessionLocal() as db:
        rows = db.scalars(
            select(ApplicationStatusEvent)
            .where(ApplicationStatusEvent.application_id == app_id)
            .order_by(ApplicationStatusEvent.id)
        )
        return [(row.from_status, row.to_status) for row in rows]


def test_unreadable_cin_end_to_end_completes_with_mandatory_review(demo, monkeypatch) -> None:
    """CIN illisible → rapport avec réserve → Analyse terminée → revue humaine obligatoire."""
    from app.models.enums import DocumentType

    original = ApplicationWorkflow._read_optional

    def unreadable_cin(application, kind):
        if kind == DocumentType.CIN:
            return None, "Document illisible (OCR).", False
        return original(application, kind)

    monkeypatch.setattr(ApplicationWorkflow, "_read_optional", staticmethod(unreadable_cin))
    app_id = demo["amina.benali"]
    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
    with SessionLocal() as db:
        application = db.get(Application, app_id)
        assert application.status == ApplicationStatus.COMPLETED
        verification = db.scalar(
            select(DocumentVerification).where(DocumentVerification.application_id == app_id)
        ).data
        result = db.scalar(select(AnalysisResult).where(AnalysisResult.application_id == app_id))
    assert verification["document_status"]["cin"] == "illisible"
    report = json.loads(result.report)
    assert report["generation_mode"] in {"llm", "llm_corrected", "deterministic_fallback"}
    assert "humaine" in json.dumps(report, ensure_ascii=False).casefold()
    assert result.skill_breakdown["review_required"] is True
    assert _events(app_id) == [
        (None, "SUBMITTED"),
        ("SUBMITTED", "PENDING"),
        ("PENDING", "PROCESSING"),
        ("PROCESSING", "COMPLETED"),
    ]


def test_karim_inconsistent_dossier_is_capped(demo) -> None:
    app_id = demo["karim.alaoui"]
    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
    with SessionLocal() as db:
        result = db.scalar(select(AnalysisResult).where(AnalysisResult.application_id == app_id))
    assert result.global_score <= 40
    assert result.skill_breakdown["review_required"] is True


def test_failed_run_records_error_transition_and_retry(demo) -> None:
    app_id = demo["youssef.tazi"]
    with SessionLocal() as db, pytest.raises(WorkflowError):
        ApplicationWorkflow(LLMClient(transport=FakeLLM({"ReportOut": RuntimeError("x")}))).run(
            db, app_id
        )
    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
    assert _events(app_id)[-4:] == [
        ("PENDING", "PROCESSING"),
        ("PROCESSING", "ERROR"),
        ("ERROR", "PROCESSING"),
        ("PROCESSING", "COMPLETED"),
    ]


def test_forbidden_transition_is_rejected(demo) -> None:
    with SessionLocal() as db:
        application = db.get(Application, demo["omar.fassi"])
        with pytest.raises(InvalidTransitionError):
            transition(db, application, ApplicationStatus.COMPLETED)


# --------------------------------------------------------------------------- stockage
def test_stored_path_is_relative_and_resolves(llm_env, tmp_path, monkeypatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    get_settings.cache_clear()
    target = tmp_path / "cv" / "abc.pdf"
    target.parent.mkdir()
    target.write_bytes(b"x")
    stored = to_stored_path(target)
    assert not Path(stored).is_absolute()
    assert resolve_upload_path(stored) == target.resolve()
    get_settings.cache_clear()


def test_stored_path_outside_root_is_refused(llm_env, tmp_path, monkeypatch) -> None:
    from app.config import get_settings

    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "root"))
    (tmp_path / "root").mkdir()
    get_settings.cache_clear()
    with pytest.raises(Exception):
        resolve_upload_path("../../etc/passwd")
    get_settings.cache_clear()


# --------------------------------------------------------------------------- espace admin
def test_admin_detail_shows_agent_outputs_history_and_cap(demo) -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.helpers import _admin, _login

    app_id = demo["karim.alaoui"]
    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
        job_id = db.get(Application, app_id).job_id
    client = TestClient(app)
    _login(client, _admin())
    page = client.get(f"/admin/applications/{app_id}").text
    for expected in (
        "Historique des statuts",
        "Candidature envoyée",
        "Analyse terminée",
        "Exigences structurées (Agent 1)",
        "Profil extrait du CV (Agent 2)",
        "Statut des justificatifs",
        "Score plafonné",
        "Revue humaine obligatoire",
        "Compétences souhaitées présentes",
        "Langues manquantes",
        "Mode de génération",
    ):
        assert expected in page, expected
    listing = client.get("/admin/applications", params={"q": "alaoui"}).text
    assert "Karim" in listing and "Amina" not in listing
    ranking = client.get(f"/admin/jobs/{job_id}/ranking").text
    assert "plafonné" in ranking
    pdf = client.get(f"/admin/applications/{app_id}/report.pdf")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert client.get("/admin/dashboard").status_code == 200


# --------------------------------------------------------------------------- sécurité
def test_oversized_request_is_rejected_before_parsing() -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from app.security.request_limits import max_request_bytes

    client = TestClient(app)
    headers = {"content-type": "application/x-www-form-urlencoded"}
    declared = client.post("/login", content=b"x" * (max_request_bytes() + 1), headers=headers)
    assert declared.status_code == 413

    def chunks():
        for _ in range(max_request_bytes() // (1024 * 1024) + 2):
            yield b"x" * (1024 * 1024)

    streamed = client.post("/login", content=chunks(), headers=headers)
    assert streamed.status_code == 413
    assert client.get("/health").status_code == 200


def test_candidate_sees_history_and_separated_missing_lists(demo) -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    app_id = demo["youssef.tazi"]
    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
    client = TestClient(app)
    token = client.get("/login").cookies["csrf_token"]
    response = client.post(
        "/login",
        data={"email": "youssef.tazi@example.test", "password": PASSWORD, "csrf_token": token},
        follow_redirects=False,
    )
    assert response.status_code == 303
    detail = client.get(f"/candidate/applications/{app_id}").text
    assert "Suivi" in detail and "Candidature envoyée" in detail and "Analyse terminée" in detail
    result = client.get(f"/candidate/applications/{app_id}/result").text
    assert "Compétences obligatoires non identifiées" in result
    assert "incohérence" not in result.casefold()  # pas de détail documentaire côté candidat


def test_processing_state_is_visible_to_other_sessions_during_analysis(demo) -> None:
    """Un autre processus (admin, récupération) voit PROCESSING + run RUNNING en cours d'analyse."""
    from app.models import WorkflowRun, WorkflowStatus

    app_id = demo["amina.benali"]
    seen: dict[str, Any] = {}

    def spy(request: dict[str, Any]) -> dict[str, Any]:
        with SessionLocal() as other:  # connexion distincte : ne voit que le validé
            seen["status"] = other.get(Application, app_id).status
            seen["run"] = other.scalar(
                select(WorkflowRun.status).where(WorkflowRun.application_id == app_id)
            )
        return FakeLLM.default("ReportOut", request)

    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM({"ReportOut": spy}))).run(db, app_id)
    assert seen == {"status": ApplicationStatus.PROCESSING, "run": WorkflowStatus.RUNNING}
