"""Robustesse du workflow : vraies transactions PostgreSQL, vrais verrous, vrais threads.

Seul le fournisseur LLM est simulé (aucun appel facturé) ; la base de test, les
contraintes SQL et les verrous ``SELECT ... FOR UPDATE`` sont réels.
"""

import threading
import time
from collections import Counter
from typing import Any

import pytest
from sqlalchemy import select, text

from app.config import get_settings
from app.db import SessionLocal
from app.models import (
    AnalysisResult,
    Application,
    ApplicationStatus,
    ExtractedProfile,
    User,
    WorkflowRun,
    WorkflowStepLog,
)
from app.models.status_event import ApplicationStatusEvent
from app.orchestration.workflow import (
    ApplicationWorkflow,
    StaleWorkflowError,
    WorkflowError,
    current_progress,
    recover_stale_processing,
    reserve_processing,
)
from app.seed import seed_demo
from app.services.llm import LLMClient
from tests.llm_fakes import FakeLLM

PASSWORD = "StrongPassword!123"
WAIT = 20


@pytest.fixture
def app_id(llm_env) -> int:
    with SessionLocal() as db:
        seed_demo(db, PASSWORD)
        return db.scalar(
            select(Application.id)
            .join(User, User.id == Application.candidate_id)
            .where(User.email == "amina.benali@example.test")
        )


def _runs(app_id: int) -> list[str]:
    with SessionLocal() as db:
        return [
            run.status.value
            for run in db.scalars(
                select(WorkflowRun)
                .where(WorkflowRun.application_id == app_id)
                .order_by(WorkflowRun.id)
            )
        ]


def _transitions(app_id: int) -> list[tuple[str | None, str]]:
    with SessionLocal() as db:
        rows = db.scalars(
            select(ApplicationStatusEvent)
            .where(ApplicationStatusEvent.application_id == app_id)
            .order_by(ApplicationStatusEvent.id)
        )
        return [(row.from_status, row.to_status) for row in rows][2:]  # après SUBMITTED/PENDING


def _status(app_id: int) -> ApplicationStatus:
    with SessionLocal() as db:
        return db.get(Application, app_id).status


def _declare_lost_and_relaunch(app_id: int, monkeypatch) -> None:
    """L'administrateur constate un worker perdu (délai dépassé) puis relance."""
    monkeypatch.setenv("WORKFLOW_STALE_TIMEOUT_SECONDS", "1")
    get_settings.cache_clear()
    time.sleep(1.2)
    with SessionLocal() as db:
        assert recover_stale_processing(db) == 1
    monkeypatch.setenv("WORKFLOW_STALE_TIMEOUT_SECONDS", "3600")
    get_settings.cache_clear()
    with SessionLocal() as db:
        reserve_processing(db, db.get(Application, app_id))
        db.commit()


def _run_in_thread(target) -> tuple[threading.Thread, dict[str, Any]]:
    outcome: dict[str, Any] = {}

    def wrapper() -> None:
        try:
            outcome["value"] = target()
        except BaseException as exc:  # noqa: BLE001 - on veut tout observer
            outcome["error"] = exc

    thread = threading.Thread(target=wrapper)
    thread.start()
    return thread, outcome


# --------------------------------------------------------------------------- défaut 1
def test_stale_worker_stopped_at_next_step_after_relaunch(app_id, monkeypatch) -> None:
    """Scénario A/B de l'audit : A bloqué pendant un agent, déclaré perdu, relancé (B)."""
    inside, release = threading.Event(), threading.Event()

    def slow_report(request: dict[str, Any]) -> dict[str, Any]:
        inside.set()
        release.wait(WAIT)
        return FakeLLM.default("ReportOut", request)

    def worker_a() -> None:
        with SessionLocal() as db:
            ApplicationWorkflow(LLMClient(transport=FakeLLM({"ReportOut": slow_report}))).run(
                db, app_id
            )

    thread, outcome = _run_in_thread(worker_a)
    assert inside.wait(WAIT)
    _declare_lost_and_relaunch(app_id, monkeypatch)
    release.set()
    thread.join(WAIT)
    # Ancienne version : A enregistrait son résultat (run ERROR → COMPLETED) et B restait
    # bloqué en PENDING. Désormais A est arrêté et n'écrit rien.
    assert isinstance(outcome.get("error"), StaleWorkflowError)
    assert _runs(app_id) == ["ERROR", "PENDING"]
    assert _status(app_id) == ApplicationStatus.PROCESSING
    with SessionLocal() as db:
        assert (
            db.scalar(select(AnalysisResult).where(AnalysisResult.application_id == app_id)) is None
        )
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id, prestarted=True)
    assert _runs(app_id) == ["ERROR", "COMPLETED"]
    assert _transitions(app_id) == [
        ("PENDING", "PROCESSING"),
        ("PROCESSING", "ERROR"),
        ("ERROR", "PROCESSING"),
        ("PROCESSING", "COMPLETED"),
    ]


def test_stale_worker_never_overwrites_the_new_workers_result(app_id, monkeypatch) -> None:
    """A a fini ses agents mais n'a pas encore enregistré ; B relance et termine avant lui."""
    original = ApplicationWorkflow._finish_success
    at_finish, release = threading.Event(), threading.Event()

    def paused_finish(self, *args, **kwargs):  # indépendant de la signature
        if threading.current_thread().name == "worker-a":
            at_finish.set()
            release.wait(WAIT)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ApplicationWorkflow, "_finish_success", paused_finish)

    def worker_a() -> None:
        with SessionLocal() as db:
            ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)

    outcome: dict[str, Any] = {}

    def wrapper() -> None:
        try:
            worker_a()
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    thread = threading.Thread(target=wrapper, name="worker-a")
    thread.start()
    assert at_finish.wait(WAIT)
    _declare_lost_and_relaunch(app_id, monkeypatch)
    with SessionLocal() as db:  # B termine complètement
        # Sans verrou bloquant laissé par A, B n'attend jamais ; borne de sécurité sinon.
        db.execute(text("SET lock_timeout = '5s'"))
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id, prestarted=True)
    with SessionLocal() as db:
        b_result = db.scalar(select(AnalysisResult).where(AnalysisResult.application_id == app_id))
        b_snapshot = (b_result.id, b_result.analyzed_at, b_result.report)
    release.set()
    thread.join(WAIT)
    assert isinstance(outcome.get("error"), StaleWorkflowError)
    with SessionLocal() as db:
        results = list(
            db.scalars(select(AnalysisResult).where(AnalysisResult.application_id == app_id))
        )
    assert len(results) == 1
    assert (results[0].id, results[0].analyzed_at, results[0].report) == b_snapshot
    assert _runs(app_id) == ["ERROR", "COMPLETED"]  # le run de A reste ERROR
    assert _transitions(app_id)[-1] == ("PROCESSING", "COMPLETED")
    assert [t for t in _transitions(app_id) if t[1] == "COMPLETED"] == [("PROCESSING", "COMPLETED")]


# --------------------------------------------------------------------------- défaut 2
def test_real_constraint_violation_leaves_a_consistent_error_state(app_id, monkeypatch) -> None:
    """Violation réelle de uq_extracted_profiles_application_id pendant une étape."""
    original = ApplicationWorkflow._run_report

    def duplicate_profile(self, db, *args, **kwargs):
        db.add(ExtractedProfile(application_id=app_id, data={}))  # doublon : rejet SQL réel
        return original(self, db, *args, **kwargs)

    monkeypatch.setattr(ApplicationWorkflow, "_run_report", duplicate_profile)
    with SessionLocal() as db, pytest.raises(WorkflowError) as raised:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
    # Ancienne version : PendingRollbackError s'échappait et la candidature restait PROCESSING.
    assert type(raised.value) is WorkflowError
    assert "IntegrityError" in repr(raised.value.__cause__)
    with SessionLocal() as db:
        application = db.get(Application, app_id)
        assert application.status == ApplicationStatus.ERROR
        assert application.error_message == "Échec technique du workflow."
        steps = [
            (row.agent, row.status.value)
            for row in db.scalars(
                select(WorkflowStepLog)
                .join(WorkflowRun)
                .where(WorkflowRun.application_id == app_id)
                .order_by(WorkflowStepLog.id)
            )
        ]
        assert (
            db.scalar(select(AnalysisResult).where(AnalysisResult.application_id == app_id)) is None
        )
    assert _runs(app_id) == ["ERROR"]
    assert steps[-1] == ("report", "ERROR")  # diagnostic conservé
    assert [s for s in steps if s[1] == "COMPLETED"] == [
        ("job_requirements", "COMPLETED"),
        ("cv_extraction", "COMPLETED"),
        ("document_verification", "COMPLETED"),
        ("matching", "COMPLETED"),
    ]
    # Et la candidature reste relançable.
    monkeypatch.setattr(ApplicationWorkflow, "_run_report", original)
    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id)
    assert _status(app_id) == ApplicationStatus.COMPLETED


# --------------------------------------------------------------------------- défaut 3
class CountingLLM(FakeLLM):
    def __init__(self) -> None:
        super().__init__()
        self.counter: Counter[str] = Counter()

    def __call__(self, provider: str, request: dict[str, Any], timeout: float) -> Any:
        with self.lock:
            self.counter[str(request["schema"].get("title"))] += 1
        time.sleep(0.05)  # élargit la fenêtre de concurrence
        return super().__call__(provider, request, timeout)


def _concurrent(app_id: int, prestarted: bool) -> tuple[list[str], CountingLLM]:
    llm = CountingLLM()
    barrier = threading.Barrier(2)
    results: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        with SessionLocal() as db:
            barrier.wait(WAIT)
            try:
                ApplicationWorkflow(LLMClient(transport=llm)).run(db, app_id, prestarted=prestarted)
                outcome = "completed"
            except WorkflowError as exc:
                outcome = f"refused: {exc}"
            except Exception as exc:  # noqa: BLE001 - ne doit jamais arriver
                outcome = f"crash: {type(exc).__name__}"
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT * 2)
    return results, llm


def _assert_single_processing(app_id: int, results: list[str], llm: CountingLLM) -> None:
    assert sorted(r.split(":")[0] for r in results) == ["completed", "refused"], results
    # Aucune double facturation : chaque agent LLM n'a été appelé qu'une fois.
    assert llm.counter == Counter(
        {
            "StructuredRequirementsOut": 1,
            "ExtractedProfileOut": 1,
            "DiplomaFactsOut": 1,
            "SemanticEvaluationOut": 1,
            "ReportOut": 1,
        }
    )
    assert _runs(app_id) == ["COMPLETED"]
    assert _transitions(app_id).count(("PENDING", "PROCESSING")) <= 1
    with SessionLocal() as db:
        assert (
            len(
                list(
                    db.scalars(
                        select(AnalysisResult).where(AnalysisResult.application_id == app_id)
                    )
                )
            )
            == 1
        )


def test_two_simultaneous_direct_runs_process_the_application_once(app_id) -> None:
    # Ancienne version : deux PENDING → PROCESSING, cinq agents facturés deux fois,
    # PendingRollbackError et un run bloqué en RUNNING.
    results, llm = _concurrent(app_id, prestarted=False)
    _assert_single_processing(app_id, results, llm)
    assert _transitions(app_id) == [("PENDING", "PROCESSING"), ("PROCESSING", "COMPLETED")]


def test_two_prestarted_workers_on_one_reservation_process_it_once(app_id) -> None:
    with SessionLocal() as db:
        reserve_processing(db, db.get(Application, app_id))
        db.commit()
    results, llm = _concurrent(app_id, prestarted=True)
    _assert_single_processing(app_id, results, llm)
    assert any("Aucun traitement réservé" in r for r in results)


def test_prestarted_worker_without_reservation_is_refused_without_side_effect(app_id) -> None:
    with SessionLocal() as db, pytest.raises(WorkflowError):
        ApplicationWorkflow(LLMClient(transport=FakeLLM())).run(db, app_id, prestarted=True)
    assert _status(app_id) == ApplicationStatus.PENDING and _runs(app_id) == []


# --------------------------------------------------------------------------- progression
def test_each_step_is_visible_while_the_workflow_runs(app_id) -> None:
    observed: dict[str, Any] = {}

    def spy_matching(request: dict[str, Any]) -> dict[str, Any]:
        with SessionLocal() as other:  # autre connexion : ne voit que le validé
            observed["progress"] = current_progress(other, app_id)
            observed["steps"] = [
                row.agent
                for row in other.scalars(
                    select(WorkflowStepLog)
                    .join(WorkflowRun)
                    .where(WorkflowRun.application_id == app_id)
                    .order_by(WorkflowStepLog.id)
                )
            ]
        return FakeLLM.default("SemanticEvaluationOut", request)

    with SessionLocal() as db:
        ApplicationWorkflow(
            LLMClient(transport=FakeLLM({"SemanticEvaluationOut": spy_matching}))
        ).run(db, app_id)
    # Ancienne version : aucune étape visible avant la fin.
    assert observed["steps"] == ["job_requirements", "cv_extraction", "document_verification"]
    assert observed["progress"]["current"] == ["matching"]
    with SessionLocal() as db:
        rows = list(
            db.scalars(
                select(WorkflowStepLog)
                .join(WorkflowRun)
                .where(WorkflowRun.application_id == app_id)
                .order_by(WorkflowStepLog.id)
            )
        )
    assert [row.agent for row in rows] == [
        "job_requirements",
        "cv_extraction",
        "document_verification",
        "matching",
        "report",
    ]
    assert all(row.finished_at >= row.started_at for row in rows)  # durées cohérentes
    sequential = rows[2:]
    for previous, current in zip(sequential, sequential[1:], strict=False):
        assert current.started_at >= previous.finished_at  # étapes 3 → 5 successives


class _WorkerKilled(BaseException):
    """Simule l'arrêt brutal du processus (non interceptable par ``except Exception``)."""


def test_progress_survives_an_abrupt_interruption(app_id, monkeypatch) -> None:
    def killed(request: dict[str, Any]) -> dict[str, Any]:
        raise _WorkerKilled

    with SessionLocal() as db, pytest.raises(_WorkerKilled):
        ApplicationWorkflow(LLMClient(transport=FakeLLM({"ReportOut": killed}))).run(db, app_id)
    with SessionLocal() as db:
        progress = current_progress(db, app_id)
    assert _status(app_id) == ApplicationStatus.PROCESSING
    assert progress["completed"] == [
        "job_requirements",
        "cv_extraction",
        "document_verification",
        "matching",
    ]
    assert progress["current"] == ["report"]
    monkeypatch.setenv("WORKFLOW_STALE_TIMEOUT_SECONDS", "1")
    get_settings.cache_clear()
    time.sleep(1.2)
    with SessionLocal() as db:
        assert recover_stale_processing(db) == 1
    get_settings.cache_clear()
    with SessionLocal() as db:
        kept = list(
            db.scalars(
                select(WorkflowStepLog.agent)
                .join(WorkflowRun)
                .where(WorkflowRun.application_id == app_id)
            )
        )
    assert _status(app_id) == ApplicationStatus.ERROR and len(kept) == 4


def test_admin_status_endpoint_exposes_current_agent(app_id) -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.helpers import _admin, _login

    client = TestClient(app)
    _login(client, _admin())
    seen: dict[str, Any] = {}

    def spy(request: dict[str, Any]) -> dict[str, Any]:
        seen["json"] = client.get(f"/admin/applications/{app_id}/status").json()
        seen["page"] = client.get(f"/admin/applications/{app_id}").text
        return FakeLLM.default("ReportOut", request)

    with SessionLocal() as db:
        ApplicationWorkflow(LLMClient(transport=FakeLLM({"ReportOut": spy}))).run(db, app_id)
    assert seen["json"]["status"] == "PROCESSING"
    assert seen["json"]["progress"]["current_labels"] == ["Agent 5 — Rapport"]
    assert len(seen["json"]["progress"]["completed"]) == 4
    assert "Agent en cours" in seen["page"] and "Agent 5 — Rapport" in seen["page"]
