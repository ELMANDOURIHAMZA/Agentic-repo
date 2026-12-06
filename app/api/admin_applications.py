import json
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db import SessionLocal, get_db
from app.models import (
    AnalysisResult,
    Application,
    ApplicationStatus,
    Document,
    Job,
    StructuredRequirements,
    User,
    WorkflowRun,
    WorkflowStepLog,
)
from app.orchestration.workflow import (
    current_progress,
    recover_stale_processing,
    reserve_processing,
    run_batch,
)
from app.security.auth import csrf_token_for, set_csrf_cookie
from app.security.dependencies import require_admin
from app.services.application_state import STATUS_LABELS
from app.services.llm import LLMClient, LLMError, resolve_provider
from app.services.presentation import all_review_reasons

router = APIRouter(prefix="/admin/applications", tags=["admin-applications"])

AGENT_LABELS = {
    "job_requirements": "Agent 1 — Exigences de l'offre",
    "cv_extraction": "Agent 2 — Extraction du CV",
    "document_verification": "Agent 3 — Vérification des documents",
    "matching": "Agent 4 — Matching",
    "report": "Agent 5 — Rapport",
}


def _progress(db: Session, application_id: int) -> dict[str, object]:
    progress = current_progress(db, application_id)
    return {
        **progress,
        "current_labels": [AGENT_LABELS.get(name, name) for name in progress["current"]],
        "completed_labels": [AGENT_LABELS.get(name, name) for name in progress["completed"]],
    }


def _csrf_valid(request: Request, token: str) -> bool:
    return bool(token and token == request.cookies.get("csrf_token"))


def _response(
    request: Request,
    template: str,
    context: dict[str, object],
    status_code: int = 200,
) -> HTMLResponse:
    token = csrf_token_for(request)
    response = request.app.state.templates.TemplateResponse(
        request, template, {**context, "csrf_token": token}, status_code=status_code
    )
    set_csrf_cookie(response, token)
    return response


def build_llm_client() -> LLMClient:
    try:
        provider = resolve_provider()
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if not provider.api_key:
        raise HTTPException(
            status_code=503,
            detail=f"Clé {provider.label} absente ({provider.key_variable}).",
        )
    return LLMClient()


def _status_options() -> list[tuple[str, str]]:
    return [(status.value, STATUS_LABELS[status]) for status in ApplicationStatus]


@router.get("", response_class=HTMLResponse)
def list_applications(
    request: Request,
    job_id: int | None = Query(default=None),
    status_filter: ApplicationStatus | None = Query(default=None, alias="status"),
    search: str = Query(default="", alias="q", max_length=100),
    page: int = Query(default=1, ge=1),
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    recover_stale_processing(db)
    page_size = 20
    query = (
        select(Application, User, Job)
        .join(User, User.id == Application.candidate_id)
        .join(Job, Job.id == Application.job_id)
        .order_by(Application.applied_at.desc())
    )
    count_query = (
        select(func.count())
        .select_from(Application)
        .join(User, User.id == Application.candidate_id)
    )
    if job_id is not None:
        query = query.where(Application.job_id == job_id)
        count_query = count_query.where(Application.job_id == job_id)
    if status_filter is not None:
        query = query.where(Application.status == status_filter)
        count_query = count_query.where(Application.status == status_filter)
    term = search.strip()
    if term:
        cleaned = "".join(char for char in term if char not in "\\%_")
        pattern = f"%{cleaned}%"
        condition = or_(
            User.first_name.ilike(pattern),
            User.last_name.ilike(pattern),
            User.email.ilike(pattern),
            func.concat(User.first_name, " ", User.last_name).ilike(pattern),
        )
        query = query.where(condition)
        count_query = count_query.where(condition)
    total = db.scalar(count_query) or 0
    rows = db.execute(query.offset((page - 1) * page_size).limit(page_size)).all()
    items = [
        {
            "application": application,
            "candidate": candidate,
            "job": job,
            "status_label": STATUS_LABELS[application.status],
        }
        for application, candidate, job in rows
    ]
    jobs = list(db.scalars(select(Job).order_by(Job.title)))
    return _response(
        request,
        "admin/applications.html",
        {
            "items": items,
            "jobs": jobs,
            "job_id": job_id,
            "status_filter": status_filter,
            "search": term,
            "statuses": _status_options(),
            "page": page,
            "pages": max(1, (total + page_size - 1) // page_size),
            "message": request.query_params.get("message"),
            "error": None,
        },
    )


def _start_selected(
    ids: list[int],
    request: Request,
    background_tasks: BackgroundTasks,
    db: Session,
    csrf_token: str,
) -> RedirectResponse:
    if not _csrf_valid(request, csrf_token):
        raise HTTPException(status_code=403, detail="CSRF validation failed")
    recover_stale_processing(db)
    valid: list[int] = []
    ignored: list[int] = []
    for application_id in dict.fromkeys(ids):
        application = db.execute(
            select(Application).where(Application.id == application_id).with_for_update()
        ).scalar_one_or_none()
        if application is None or application.status not in {
            ApplicationStatus.PENDING,
            ApplicationStatus.ERROR,
        }:
            ignored.append(application_id)
            continue
        reserve_processing(db, application)  # statut + run PENDING : une seule transaction
        valid.append(application_id)
    llm_client = build_llm_client() if valid else None
    db.commit()
    if valid:
        background_tasks.add_task(
            run_batch,
            valid,
            session_factory=SessionLocal,
            llm_client=llm_client,
            prestarted=True,
        )
    parts = []
    if valid:
        parts.append(f"{len(valid)} traitement(s) lancé(s).")
    if ignored:
        parts.append(f"{len(ignored)} candidature(s) ignorée(s), statut invalide.")
    if not parts:
        parts.append("Aucune candidature sélectionnée.")
    return RedirectResponse(f"/admin/applications?message={'+'.join(parts)}", status_code=303)


@router.post("/process")
def process_selected(
    request: Request,
    background_tasks: BackgroundTasks,
    application_ids: Annotated[list[int], Form()] = [],
    csrf_token: Annotated[str, Form()] = "",
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> RedirectResponse:
    return _start_selected(application_ids, request, background_tasks, db, csrf_token)


@router.post("/{application_id}/retry")
def retry_application(
    application_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    csrf_token: Annotated[str, Form()] = "",
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> RedirectResponse:
    return _start_selected([application_id], request, background_tasks, db, csrf_token)


@router.get("/{application_id}", response_class=HTMLResponse)
def application_detail(
    application_id: int,
    request: Request,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    row = db.execute(
        select(Application, User, Job)
        .join(User, User.id == Application.candidate_id)
        .join(Job, Job.id == Application.job_id)
        .where(Application.id == application_id)
    ).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Candidature introuvable")
    application, candidate, job = row
    analysis = db.scalar(
        select(AnalysisResult).where(AnalysisResult.application_id == application.id)
    )
    report: dict[str, object] | None = None
    if analysis is not None:
        try:
            report = json.loads(analysis.report)
        except json.JSONDecodeError:
            report = None
    verification = application.document_verification
    runs = list(
        db.scalars(
            select(WorkflowRun)
            .where(WorkflowRun.application_id == application.id)
            .order_by(WorkflowRun.created_at.desc())
        )
    )
    steps = (
        list(
            db.scalars(
                select(WorkflowStepLog)
                .where(WorkflowStepLog.workflow_run_id.in_([run.id for run in runs]))
                .order_by(WorkflowStepLog.started_at)
            )
        )
        if runs
        else []
    )
    documents = list(db.scalars(select(Document).where(Document.application_id == application.id)))
    requirements = db.scalar(
        select(StructuredRequirements).where(StructuredRequirements.job_id == job.id)
    )
    profile = application.extracted_profile
    breakdown = (analysis.skill_breakdown or {}) if analysis is not None else {}
    reasons = all_review_reasons(verification.data if verification else None, breakdown)
    return _response(
        request,
        "admin/application_detail.html",
        {
            "application": application,
            "candidate": candidate,
            "job": job,
            "analysis": analysis,
            "report": report,
            "verification": verification,
            "documents": documents,
            "steps": steps,
            "review_reasons": reasons,
            "breakdown": breakdown,
            "profile": profile.data if profile else None,
            "requirements": requirements.data if requirements else None,
            "status_events": list(application.status_events),
            "status_labels": {status.value: label for status, label in STATUS_LABELS.items()},
            "status_label": STATUS_LABELS[application.status],
            "progress": _progress(db, application.id),
            "agent_labels": AGENT_LABELS,
            "error": None,
        },
    )


@router.get("/{application_id}/status", response_class=JSONResponse)
def application_status(
    application_id: int,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> JSONResponse:
    application = db.get(Application, application_id)
    if application is None:
        raise HTTPException(status_code=404, detail="Candidature introuvable")
    return JSONResponse(
        {
            "id": application.id,
            "status": application.status.value,
            "status_label": STATUS_LABELS[application.status],
            "error_message": application.error_message,
            "progress": _progress(db, application.id),
        }
    )
