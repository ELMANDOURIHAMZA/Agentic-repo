"""Jeu de démonstration unique : app/seed.py + app/demo_data.py (commande ``seed-demo``)."""

from sqlalchemy import func, select

from app.config import get_settings
from app.db import SessionLocal
from app.models import (
    Application,
    ApplicationStatus,
    ApplicationStatusEvent,
    Document,
    DocumentType,
    Job,
    User,
    UserRole,
    WorkflowRun,
)
from app.seed import seed_demo
from app.services.document_reader import read_document, resolve_upload_path

PASSWORD = "StrongPassword!123"


def test_seed_creates_two_jobs_five_pending_applications_and_fifteen_encrypted_documents(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(get_settings(), "upload_dir", str(tmp_path))

    with SessionLocal() as db:
        report = seed_demo(db, PASSWORD)

    assert (report.users, report.jobs, report.applications, report.documents) == (6, 2, 5, 15)
    with SessionLocal() as db:
        assert db.scalar(select(func.count()).select_from(Job).where(Job.is_demo.is_(True))) == 2
        demo_candidates = select(func.count()).select_from(User)
        demo_candidates = demo_candidates.where(
            User.is_demo.is_(True), User.role == UserRole.CANDIDATE
        )
        assert db.scalar(demo_candidates) == 5
        assert set(db.scalars(select(Application.status))) == {ApplicationStatus.PENDING}
        assert db.scalar(select(func.count()).select_from(WorkflowRun)) == 0  # aucune IA lancée
        # Historique : création (SUBMITTED) puis dossier complet (PENDING) pour chaque dossier.
        assert db.scalar(select(func.count()).select_from(ApplicationStatusEvent)) == 10

        documents = list(db.scalars(select(Document)))
        assert len(documents) == 15
        for document in documents:
            assert document.stored_path.endswith(".pdf")
            assert (
                resolve_upload_path(document.stored_path)
                .read_bytes()
                .startswith(b"AGENTIC-DOC-ENC1:")
            )

        # Incohérence volontaire de Karim : diplôme au nom d'une autre personne.
        karim = db.scalar(select(User).where(User.email == "karim.alaoui@example.test"))
        assert karim is not None
        diploma = db.scalar(
            select(Document)
            .join(Application, Application.id == Document.application_id)
            .where(
                Application.candidate_id == karim.id,
                Document.document_type == DocumentType.DIPLOMA,
            )
        )
        assert diploma is not None
        diploma_text = read_document(diploma.stored_path)
        assert "Prénom : Mehdi" in diploma_text
        assert "Nom : Chraibi" in diploma_text
        assert b"Mehdi" not in resolve_upload_path(diploma.stored_path).read_bytes()


def test_seed_never_touches_real_applicants_on_demo_jobs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "upload_dir", str(tmp_path))
    with SessionLocal() as db:
        seed_demo(db, PASSWORD)

    with SessionLocal() as db:
        demo_job = db.scalar(select(Job).where(Job.is_demo.is_(True)))
        assert demo_job is not None
        real_candidate = User(
            first_name="Real",
            last_name="Candidate",
            email="real-candidate@example.test",
            password_hash="not-used-in-this-test",
            role=UserRole.CANDIDATE,
            is_demo=False,
        )
        db.add(real_candidate)
        db.flush()
        application = Application(
            candidate_id=real_candidate.id,
            job_id=demo_job.id,
            status=ApplicationStatus.PENDING,
        )
        db.add(application)
        db.commit()
        real_application_id = application.id

    with SessionLocal() as db:
        second = seed_demo(db, PASSWORD)

    assert (second.users, second.jobs, second.applications, second.documents) == (0, 0, 0, 0)
    with SessionLocal() as db:
        assert db.get(Application, real_application_id) is not None
        assert db.scalar(select(func.count()).select_from(Job).where(Job.is_demo.is_(True))) == 2
        assert db.scalar(select(func.count()).select_from(Application)) == 6
