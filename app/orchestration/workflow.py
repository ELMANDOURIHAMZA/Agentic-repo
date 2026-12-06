import asyncio
import hashlib
import json
import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.agents.cv_extraction import CVExtractionAgent, CVExtractionInput
from app.agents.document_verification import (
    DocumentVerificationAgent,
    DocumentVerificationInput,
)
from app.agents.job_requirement import JobRequirementAgent, JobRequirementInput
from app.agents.matching import MatchingAgent, MatchingInput
from app.agents.report import ReportAgent, ReportInput
from app.config import get_settings
from app.models import (
    AnalysisResult,
    Application,
    ApplicationStatus,
    Document,
    DocumentType,
    DocumentVerification,
    ExtractedProfile,
    Job,
    StructuredRequirements,
    User,
    WorkflowRun,
    WorkflowStatus,
    WorkflowStepLog,
)
from app.schemas.agent_outputs import DeclaredIdentityOut, ExtractedProfileOut
from app.services.application_state import InvalidTransitionError, can_transition, transition
from app.services.document_reader import DocumentReadError, read_document
from app.services.llm import LLMClient
from app.services.privacy import extract_cv_identity

logger = logging.getLogger(__name__)
_AGENT_NAMES = ("job_requirements", "cv_extraction", "document_verification", "matching", "report")
_SOURCE_HASH_KEY = "_workflow_source_hash"


class WorkflowError(RuntimeError):
    """Erreur explicite d'exécution du workflow."""


class StaleWorkflowError(WorkflowError):
    """Le traitement a été déclaré interrompu (et peut-être relancé) pendant l'exécution."""


# Ordre des verrous, identique partout pour éviter les interblocages :
# d'abord la ligne du run (workflow_runs), ensuite celle de la candidature (applications).
def _lock_run(db: Session, run_id: int) -> WorkflowRun | None:
    return db.execute(
        select(WorkflowRun)
        .where(WorkflowRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()


def _lock_application(db: Session, application_id: int) -> Application | None:
    return db.execute(
        select(Application)
        .where(Application.id == application_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()


def _diagnostic(exc: BaseException) -> str:
    """Diagnostic loggable : type d'erreur et contrainte SQL, jamais les valeurs ni les secrets."""
    constraint = getattr(getattr(getattr(exc, "orig", None), "diag", None), "constraint_name", None)
    return f"{type(exc).__name__}" + (f" (contrainte {constraint})" if constraint else "")


def current_progress(db: Session, application_id: int) -> dict[str, Any]:
    """Étapes validées du run en cours et agent en cours d'exécution (ordre fixe du workflow)."""
    run = db.scalar(
        select(WorkflowRun)
        .where(
            WorkflowRun.application_id == application_id,
            WorkflowRun.status == WorkflowStatus.RUNNING,
        )
        .order_by(WorkflowRun.id.desc())
    )
    if run is None:
        return {"running": False, "completed": [], "current": []}
    completed = list(
        db.scalars(
            select(WorkflowStepLog.agent)
            .where(
                WorkflowStepLog.workflow_run_id == run.id,
                WorkflowStepLog.status == WorkflowStatus.COMPLETED,
            )
            .order_by(WorkflowStepLog.id)
        )
    )
    done = set(completed)
    first_pending = next((name for name in _AGENT_NAMES if name not in done), None)
    if first_pending in {"job_requirements", "cv_extraction"}:  # agents 1 et 2 en parallèle
        current = [name for name in _AGENT_NAMES[:2] if name not in done]
    else:
        current = [first_pending] if first_pending else []
    return {"running": True, "completed": completed, "current": current}


def _now() -> datetime:
    return datetime.now(UTC)


def _safe_error(exc: BaseException) -> str:
    error_names = {
        "DocumentReadError": "Document illisible ou introuvable.",
        "LLMError": "Erreur du fournisseur LLM.",
        "JobRequirementAgentError": "Échec de structuration de l'offre.",
        "CVExtractionAgentError": "Échec d'extraction du CV.",
        "DocumentVerificationAgentError": "Échec de vérification documentaire.",
        "MatchingAgentError": "Échec du matching.",
        "ReportAgentError": "Échec de génération du rapport.",
    }
    return error_names.get(type(exc).__name__, "Échec technique du workflow.")


def _job_source_hash(job: Job) -> str:
    source = {
        "title": job.title,
        "description": job.description,
        "required_degree": job.required_degree,
        "required_experience_years": job.required_experience_years,
        "required_skills": job.required_skills,
        "preferred_skills": job.preferred_skills,
        "required_certifications": job.required_certifications,
        "languages": job.languages,
        "other_requirements": job.other_requirements,
    }
    return hashlib.sha256(
        json.dumps(source, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _application_source_hash(
    job: Job, application: Application, candidate_identity: tuple[str, str]
) -> str:
    source = {
        "job": _job_source_hash(job),
        "candidate_identity": candidate_identity,
        "documents": sorted(
            (document.document_type.value, document.stored_path)
            for document in application.documents
        ),
    }
    return hashlib.sha256(
        json.dumps(source, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _document_for(application: Application, kind: DocumentType) -> Document:
    document = next((item for item in application.documents if item.document_type == kind), None)
    if document is None:
        raise WorkflowError(f"Document {kind.value} manquant.")
    return document


def recover_stale_processing(db: Session) -> int:
    """Récupère les traitements abandonnés (crash, redémarrage) en erreurs relançables.

    Trois cas, tous traités sans double exécution possible :
    1. run ``RUNNING`` plus ancien que le délai : le worker est considéré perdu ;
    2. run ``PENDING`` plus ancien que le délai : la tâche de fond n'a jamais démarré ;
    3. candidature ``PROCESSING`` sans aucun run actif (orphelin) : la transition et la
       création du run sont atomiques (voir ``reserve_processing``), donc cet état ne peut
       venir que d'une donnée antérieure ou d'une interruption : elle est récupérée de suite.
    """
    cutoff = _now() - timedelta(seconds=get_settings().workflow_stale_timeout_seconds)
    recovered: set[int] = set()
    # FOR UPDATE : un worker qui termine au même instant garde la main ; après son commit,
    # PostgreSQL réévalue la condition et le run COMPLETED n'est plus sélectionné.
    stale_runs = list(
        db.scalars(
            select(WorkflowRun)
            .where(
                ((WorkflowRun.status == WorkflowStatus.RUNNING) & (WorkflowRun.started_at < cutoff))
                | (
                    (WorkflowRun.status == WorkflowStatus.PENDING)
                    & (WorkflowRun.created_at < cutoff)
                )
            )
            .order_by(WorkflowRun.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    )
    for run in stale_runs:
        run.status = WorkflowStatus.ERROR
        run.finished_at = _now()
        recovered.add(run.application_id)
    active_ids = set(
        db.scalars(
            select(WorkflowRun.application_id).where(
                WorkflowRun.status.in_([WorkflowStatus.PENDING, WorkflowStatus.RUNNING])
            )
        )
    )
    orphan_ids = (
        set(
            db.scalars(
                select(Application.id).where(Application.status == ApplicationStatus.PROCESSING)
            )
        )
        - active_ids
    )
    recovered |= orphan_ids
    for application_id in sorted(recovered):
        application = _lock_application(db, application_id)
        if application is not None and application.status == ApplicationStatus.PROCESSING:
            transition(db, application, ApplicationStatus.ERROR, "Traitement interrompu (récupéré)")
            application.error_message = "Traitement interrompu ; relance nécessaire."
    if recovered:
        db.commit()
    return len(recovered)


def reserve_processing(db: Session, application: Application) -> WorkflowRun:
    """Passe la candidature en PROCESSING et crée son run PENDING dans la même transaction."""
    if not can_transition(application.status, ApplicationStatus.PROCESSING):
        raise WorkflowError(f"Transition interdite: {application.status.value} vers PROCESSING.")
    note = (
        "Relance manuelle par l'administrateur"
        if application.status == ApplicationStatus.ERROR
        else "Lancement manuel par l'administrateur"
    )
    transition(db, application, ApplicationStatus.PROCESSING, note)
    application.error_message = None
    run = WorkflowRun(application_id=application.id, status=WorkflowStatus.PENDING)
    db.add(run)
    db.flush()
    return run


class ApplicationWorkflow:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm_client = llm_client or LLMClient()

    def run(self, db: Session, application_id: int, *, prestarted: bool = False) -> WorkflowRun:
        """Exécute les cinq agents pour une candidature, sans jamais la traiter deux fois.

        La réservation est faite sous verrou (run PENDING puis candidature) et validée avant
        le premier appel LLM : un second appel simultané attend ce verrou, puis constate que
        la candidature est déjà prise et repart sans rien facturer.
        """
        pending_run = db.execute(
            select(WorkflowRun)
            .where(
                WorkflowRun.application_id == application_id,
                WorkflowRun.status == WorkflowStatus.PENDING,
            )
            .order_by(WorkflowRun.id.desc())
            .limit(1)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        application = _lock_application(db, application_id)
        if application is None:
            db.rollback()
            raise WorkflowError("Candidature introuvable.")
        allowed_statuses = (
            {ApplicationStatus.PROCESSING}
            if prestarted
            else {ApplicationStatus.PENDING, ApplicationStatus.ERROR}
        )
        if application.status not in allowed_statuses:
            status = application.status.value
            db.rollback()
            raise WorkflowError(f"Workflow refusé pour le statut {status}.")
        if prestarted and pending_run is None:
            db.rollback()
            raise WorkflowError(
                "Aucun traitement réservé pour cette candidature : exécution refusée "
                "(déjà prise en charge par un autre worker)."
            )
        job = db.get(Job, application.job_id)
        if job is None:
            if application.status == ApplicationStatus.PROCESSING:
                transition(db, application, ApplicationStatus.ERROR, "Offre introuvable")
                application.error_message = "Offre introuvable."
                if pending_run is not None:
                    pending_run.status = WorkflowStatus.ERROR
                    pending_run.finished_at = _now()
                db.commit()
            else:
                db.rollback()
            raise WorkflowError("Offre introuvable.")

        if not prestarted:
            self._transition(db, application, ApplicationStatus.PROCESSING)
        application.error_message = None
        workflow_run = pending_run
        if workflow_run is None:
            workflow_run = WorkflowRun(application_id=application.id)
            db.add(workflow_run)
        workflow_run.status = WorkflowStatus.RUNNING
        workflow_run.started_at = _now()
        # Validé tout de suite (et verrous libérés) : PROCESSING et le run RUNNING sont
        # visibles pendant l'analyse et un worker tué est détecté par recover_stale_processing.
        db.commit()
        run_id = self._run_id = workflow_run.id
        self._mark = workflow_run.started_at
        try:
            requirements, profile = self._run_first_steps(db, application, job, workflow_run)
            verification = self._run_verification(db, application, profile, workflow_run)
            matching = self._run_matching(
                db,
                requirements,
                profile,
                verification,
                workflow_run,
                reference_date=workflow_run.started_at.date(),
            )
            report = self._run_report(
                db, requirements, profile, verification, matching, workflow_run
            )
            self._finish_success(db, application_id, run_id, matching, report)
            return workflow_run
        except StaleWorkflowError:
            db.rollback()
            raise  # ne jamais toucher à une candidature reprise par un autre traitement
        except Exception as exc:
            if not self._finish_failure(db, application_id, run_id, exc):
                raise StaleWorkflowError(
                    "Traitement interrompu entre-temps : échec non enregistré."
                ) from exc
            raise WorkflowError("Le workflow a échoué.") from exc

    def _run_first_steps(
        self,
        db: Session,
        application: Application,
        job: Job,
        workflow_run: WorkflowRun,
    ) -> tuple[Any, Any]:
        existing = db.scalar(
            select(StructuredRequirements).where(StructuredRequirements.job_id == job.id)
        )
        source_hash = _job_source_hash(job)
        candidate = db.get(User, application.candidate_id)
        if candidate is None:
            raise WorkflowError("Candidat introuvable.")
        candidate_identity = (candidate.first_name, candidate.last_name)
        source_application_hash = _application_source_hash(job, application, candidate_identity)
        existing_profile = db.scalar(
            select(ExtractedProfile).where(ExtractedProfile.application_id == application.id)
        )

        async def run_parallel() -> list[Any]:
            return await asyncio.gather(
                self._requirements_task(job, existing, source_hash),
                self._profile_task(
                    application, existing_profile, source_application_hash, candidate_identity
                ),
                return_exceptions=True,
            )

        parallel_start = _now()
        results = asyncio.run(run_parallel())
        requirements_result, profile_result = results
        if isinstance(requirements_result, Exception):
            self._log_step(
                db,
                workflow_run,
                "job_requirements",
                WorkflowStatus.ERROR,
                _safe_error(requirements_result),
                started_at=parallel_start,
            )
        else:
            self._persist_requirements(db, job, requirements_result, source_hash)
            self._log_step(
                db,
                workflow_run,
                "job_requirements",
                WorkflowStatus.COMPLETED,
                started_at=parallel_start,
            )
        if isinstance(profile_result, Exception):
            self._log_step(
                db,
                workflow_run,
                "cv_extraction",
                WorkflowStatus.ERROR,
                _safe_error(profile_result),
                started_at=parallel_start,
            )
        else:
            profile_data = profile_result.model_dump(mode="json", exclude_none=True)
            profile_data[_SOURCE_HASH_KEY] = source_application_hash
            if existing_profile is None:
                db.add(ExtractedProfile(application_id=application.id, data=profile_data))
            else:
                existing_profile.data = profile_data
            self._log_step(
                db,
                workflow_run,
                "cv_extraction",
                WorkflowStatus.COMPLETED,
                started_at=parallel_start,
            )
        if isinstance(requirements_result, Exception):
            raise requirements_result
        if isinstance(profile_result, Exception):
            raise profile_result
        requirements, profile = requirements_result, profile_result
        self._mark = _now()
        db.flush()
        return requirements, profile

    async def _requirements_task(
        self, job: Job, existing: StructuredRequirements | None, source_hash: str
    ) -> Any:
        log = self._step_context("job_requirements")
        if existing and existing.data.get(_SOURCE_HASH_KEY) == source_hash:
            from app.schemas.agent_outputs import StructuredRequirementsOut

            log["output"] = StructuredRequirementsOut.model_validate(
                {key: value for key, value in existing.data.items() if key != _SOURCE_HASH_KEY}
            )
            return log["output"]
        return await asyncio.to_thread(
            JobRequirementAgent(self._llm_client).run,
            JobRequirementInput(
                title=job.title,
                description=job.description,
                required_degree=job.required_degree or "",
                minimum_experience_years=job.required_experience_years,
                required_skills=[str(value) for value in job.required_skills],
                preferred_skills=[str(value) for value in job.preferred_skills],
                required_certifications=[str(value) for value in job.required_certifications],
                languages=[str(value) for value in job.languages],
                other_requirements=job.other_requirements or "",
            ),
        )

    async def _profile_task(
        self,
        application: Application,
        existing: ExtractedProfile | None,
        source_hash: str,
        candidate_identity: tuple[str, str],
    ) -> Any:
        if existing and existing.data.get(_SOURCE_HASH_KEY) == source_hash:
            return ExtractedProfileOut.model_validate(
                {key: value for key, value in existing.data.items() if key != _SOURCE_HASH_KEY}
            )
        document = _document_for(application, DocumentType.CV)
        text = await asyncio.to_thread(read_document, document.stored_path)
        cv_identity = extract_cv_identity(text) or candidate_identity
        personal_data = [
            candidate_identity[0],
            candidate_identity[1],
            " ".join(candidate_identity),
            cv_identity[0],
            cv_identity[1],
            " ".join(cv_identity),
        ]
        profile = await asyncio.to_thread(
            CVExtractionAgent(self._llm_client).run,
            CVExtractionInput(cv_text=text, personal_data_to_redact=personal_data),
        )
        # Name comparison uses the locally extracted CV identity; no name reaches Groq.
        identity = DeclaredIdentityOut(first_name=cv_identity[0], last_name=cv_identity[1])
        return profile.model_copy(update={"declared_identity": identity})

    def _step_context(self, name: str) -> dict[str, Any]:
        return {"name": name, "started": _now()}

    @staticmethod
    def _persist_requirements(db: Session, job: Job, requirements: Any, source_hash: str) -> None:
        """Enregistre les exigences ; sûr si deux workflows de la même offre se croisent."""
        data = requirements.model_dump(mode="json")
        data[_SOURCE_HASH_KEY] = source_hash
        existing = db.scalar(
            select(StructuredRequirements).where(StructuredRequirements.job_id == job.id)
        )
        if existing is None:
            try:
                with db.begin_nested():  # SAVEPOINT : un conflit n'invalide pas la transaction
                    db.add(StructuredRequirements(job_id=job.id, data=data))
                    db.flush()
                return
            except IntegrityError:
                existing = db.scalar(
                    select(StructuredRequirements).where(StructuredRequirements.job_id == job.id)
                )
        if existing is not None:
            existing.data = data
        db.flush()

    def _run_verification(
        self,
        db: Session,
        application: Application,
        profile: Any,
        workflow_run: WorkflowRun,
    ) -> Any:
        diploma_text, diploma_error, diploma_missing = self._read_optional(
            application, DocumentType.DIPLOMA
        )
        cin_text, cin_error, cin_missing = self._read_optional(application, DocumentType.CIN)
        try:
            verification = DocumentVerificationAgent(self._llm_client).run(
                DocumentVerificationInput(
                    diploma_text=diploma_text,
                    cin_text=cin_text,
                    cv_profile=profile,
                    diploma_read_error=diploma_error,
                    cin_read_error=cin_error,
                    diploma_missing=diploma_missing,
                    cin_missing=cin_missing,
                )
            )
            existing = db.scalar(
                select(DocumentVerification).where(
                    DocumentVerification.application_id == application.id
                )
            )
            verification_data = verification.model_dump(mode="json")
            if existing is None:
                db.add(
                    DocumentVerification(
                        application_id=application.id,
                        data=verification_data,
                    )
                )
            else:
                existing.data = verification_data
            db.flush()
            self._log_step(db, workflow_run, "document_verification", WorkflowStatus.COMPLETED)
            return verification
        except Exception as exc:
            self._log_step(
                db,
                workflow_run,
                "document_verification",
                WorkflowStatus.ERROR,
                _safe_error(exc),
            )
            raise

    @staticmethod
    def _read_optional(
        application: Application, kind: DocumentType
    ) -> tuple[str | None, str | None, bool]:
        """(texte, erreur de lecture, document manquant) : manquant ≠ illisible."""
        try:
            document = _document_for(application, kind)
        except WorkflowError:
            return None, None, True
        try:
            return read_document(document.stored_path), None, False
        except DocumentReadError as exc:
            logger.warning("Justificatif %s illisible : %s", kind.value, exc)
            return None, _safe_error(exc), False

    def _run_matching(
        self,
        db: Session,
        requirements: Any,
        profile: Any,
        verification: Any,
        workflow_run: WorkflowRun,
        reference_date: Any = None,
    ) -> Any:
        try:
            result = MatchingAgent(self._llm_client).run(
                MatchingInput(
                    requirements=requirements,
                    profile=profile,
                    document_verification=verification,
                    reference_date=reference_date,
                )
            )
            self._log_step(db, workflow_run, "matching", WorkflowStatus.COMPLETED)
            return result
        except Exception as exc:
            self._log_step(db, workflow_run, "matching", WorkflowStatus.ERROR, _safe_error(exc))
            raise

    def _run_report(
        self,
        db: Session,
        requirements: Any,
        profile: Any,
        verification: Any,
        matching: Any,
        workflow_run: WorkflowRun,
    ) -> Any:
        try:
            result = ReportAgent(self._llm_client).run(
                ReportInput(
                    requirements=requirements,
                    profile=profile,
                    document_verification=verification,
                    matching=matching,
                )
            )
            self._log_step(db, workflow_run, "report", WorkflowStatus.COMPLETED)
            return result
        except Exception as exc:
            self._log_step(db, workflow_run, "report", WorkflowStatus.ERROR, _safe_error(exc))
            raise

    @staticmethod
    def _persist_analysis(
        db: Session, application: Application, matching: Any, report: Any
    ) -> None:
        values = {
            "global_score": matching.global_score,
            "score_details": {
                criterion.name: {
                    "score": criterion.score,
                    "weight": criterion.weight,
                    "justification": criterion.justification,
                    "evidence": criterion.evidence,
                }
                for criterion in matching.criteria
            },
            "matching_skills": matching.matching_skills,
            "missing_skills": matching.missing_skills,
            "matching_certifications": matching.matching_certifications,
            "missing_certifications": matching.missing_certifications,
            "skill_breakdown": {
                "partial_skills": matching.partial_skills,
                "matching_preferred_skills": matching.matching_preferred_skills,
                "missing_preferred_skills": matching.missing_preferred_skills,
                "matching_languages": matching.matching_languages,
                "missing_languages": matching.missing_languages,
                "not_verifiable": matching.not_verifiable,
                "review_required": matching.review_required,
                "review_reasons": matching.review_reasons,
                "score_cap": matching.score_cap,
                "uncapped_score": matching.uncapped_score,
                "reference_date": matching.reference_date.isoformat()
                if matching.reference_date
                else None,
            },
            "report": report.model_dump_json(),
        }
        existing = db.scalar(
            select(AnalysisResult).where(AnalysisResult.application_id == application.id)
        )
        if existing is None:
            db.add(AnalysisResult(application_id=application.id, **values))
        else:  # contrainte d'unicité : une relance met à jour le résultat au lieu d'échouer
            for key, value in values.items():
                setattr(existing, key, value)
            existing.analyzed_at = _now()
        db.flush()

    def _log_step(
        self,
        db: Session,
        workflow_run: WorkflowRun,
        agent: str,
        status: WorkflowStatus,
        error: str | None = None,
        started_at: datetime | None = None,
    ) -> None:
        """Trace une étape avec sa vraie durée (début = fin de l'étape précédente).

        Chaque étape est validée dès sa fin : l'administrateur voit la progression en temps
        réel et les étapes terminées restent visibles après une interruption.
        """
        finished = _now()
        run_id = self._run_id
        step_start = started_at or getattr(self, "_mark", None) or finished

        if status == WorkflowStatus.ERROR:
            # Étape en échec : ses écritures partielles sont annulées (la transaction peut
            # même être inutilisable après une erreur SQL) ; seule la trace d'erreur est gardée.
            db.rollback()
        db.add(
            WorkflowStepLog(
                workflow_run_id=run_id,
                agent=agent,
                status=status,
                started_at=step_start,
                finished_at=finished,
                error_message=error,
            )
        )
        if started_at is None:
            self._mark = finished
        self._commit_if_owner(db, run_id)

    @staticmethod
    def _commit_if_owner(db: Session, run_id: int) -> None:
        """Valide l'étape (progression visible en temps réel) si le run appartient encore à
        ce worker. Sinon (déclaré interrompu ou remplacé), rien n'est écrit et le worker
        s'arrête avant tout nouvel appel LLM.
        """
        db.flush()
        current = _lock_run(db, run_id)
        if current is None or current.status != WorkflowStatus.RUNNING:
            db.rollback()
            raise StaleWorkflowError("Run interrompu ou remplacé : étape non enregistrée.")
        db.commit()

    @staticmethod
    def _transition(
        db: Session, application: Application, target: ApplicationStatus, note: str | None = None
    ) -> None:
        try:
            transition(db, application, target, note)
        except InvalidTransitionError as exc:
            raise WorkflowError(str(exc)) from exc

    def _finish_success(
        self, db: Session, application_id: int, run_id: int, matching: Any, report: Any
    ) -> None:
        """Enregistre le résultat uniquement si ce worker possède encore le traitement.

        Verrous (run puis candidature) pris AVANT d'écrire : le run doit être RUNNING, être
        le plus récent de la candidature, et la candidature doit être PROCESSING. Un ancien
        worker déclaré interrompu (run ERROR) ou remplacé par une relance ne peut donc
        jamais écraser le résultat d'un nouveau worker.
        """
        workflow_run = _lock_run(db, run_id)
        application = _lock_application(db, application_id)
        newer_run = db.scalar(
            select(WorkflowRun.id)
            .where(WorkflowRun.application_id == application_id, WorkflowRun.id > run_id)
            .limit(1)
        )
        if (
            workflow_run is None
            or application is None
            or workflow_run.status != WorkflowStatus.RUNNING
            or application.status != ApplicationStatus.PROCESSING
            or newer_run is not None
        ):
            db.rollback()
            raise StaleWorkflowError("Traitement interrompu entre-temps : résultat non enregistré.")
        self._persist_analysis(db, application, matching, report)
        self._transition(db, application, ApplicationStatus.COMPLETED, "Cinq agents terminés")
        workflow_run.status = WorkflowStatus.COMPLETED
        workflow_run.finished_at = _now()
        db.commit()

    @staticmethod
    def _finish_failure(db: Session, application_id: int, run_id: int, exc: BaseException) -> bool:
        """Enregistre l'échec de façon cohérente ; False si le run n'appartient plus au worker.

        La transaction en cours peut être inutilisable (violation de contrainte, flush
        échoué) : elle est toujours annulée avant toute nouvelle requête. Le message stocké
        est générique ; le log ne contient que le type d'erreur et la contrainte en cause.
        """
        message = _safe_error(exc)
        logger.error("Workflow (run %s) en échec : %s", run_id, _diagnostic(exc))
        try:
            db.rollback()
            workflow_run = _lock_run(db, run_id)
            application = _lock_application(db, application_id)
            if workflow_run is None or workflow_run.status != WorkflowStatus.RUNNING:
                db.rollback()
                return False
            workflow_run.status = WorkflowStatus.ERROR
            workflow_run.finished_at = _now()
            if application is not None and application.status == ApplicationStatus.PROCESSING:
                transition(db, application, ApplicationStatus.ERROR, message)
                application.error_message = message
            db.commit()
        except SQLAlchemyError as db_exc:
            # Base indisponible : l'état sera repris par recover_stale_processing.
            db.rollback()
            logger.error("Échec non enregistré (run %s) : %s", run_id, _diagnostic(db_exc))
        return True


def run_batch(
    application_ids: Iterable[int],
    *,
    session_factory: Any,
    llm_client: LLMClient | None = None,
    prestarted: bool = False,
    max_workers: int | None = None,
) -> dict[int, str]:
    """Traite un lot de candidatures avec une concurrence bornée (WORKFLOW_MAX_CONCURRENCY).

    Chaque candidature utilise sa propre session et son propre workflow : une erreur
    sur l'une n'affecte jamais les autres.
    """
    ids = list(dict.fromkeys(application_ids))
    workers = max(1, min(max_workers or get_settings().workflow_max_concurrency, len(ids) or 1))

    def process(application_id: int) -> tuple[int, str]:
        db = session_factory()
        try:
            ApplicationWorkflow(llm_client).run(db, application_id, prestarted=prestarted)
            return application_id, "completed"
        except WorkflowError:
            return application_id, "error"
        except Exception as exc:  # une erreur inattendue n'interrompt jamais le lot
            db.rollback()
            logger.error("Candidature %s : erreur inattendue %s", application_id, _diagnostic(exc))
            return application_id, "error"
        finally:
            db.close()

    if workers == 1:
        return dict(process(application_id) for application_id in ids)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="workflow") as pool:
        return dict(pool.map(process, ids))
