"""Machine à états des candidatures (fiche technique, section 4).

SUBMITTED (Candidature envoyée) → PENDING (En attente de traitement)
→ PROCESSING (En cours de traitement) → COMPLETED (Analyse terminée) | ERROR (Erreur de
traitement) ; ERROR → PROCESSING permet la relance. Chaque transition est tracée dans
``application_status_events`` : aucune étape n'est invisible, même lorsqu'elle est brève.
"""

from sqlalchemy.orm import Session

from app.models.application import Application
from app.models.enums import ApplicationStatus
from app.models.status_event import ApplicationStatusEvent

_ALLOWED_TRANSITIONS: dict[ApplicationStatus, set[ApplicationStatus]] = {
    ApplicationStatus.SUBMITTED: {ApplicationStatus.PENDING},
    ApplicationStatus.PENDING: {ApplicationStatus.PROCESSING},
    ApplicationStatus.PROCESSING: {
        ApplicationStatus.COMPLETED,
        ApplicationStatus.ERROR,
    },
    ApplicationStatus.ERROR: {ApplicationStatus.PROCESSING},
    ApplicationStatus.COMPLETED: set(),
}

STATUS_LABELS = {
    ApplicationStatus.SUBMITTED: "Candidature envoyée",
    ApplicationStatus.PENDING: "En attente de traitement",
    ApplicationStatus.PROCESSING: "En cours de traitement",
    ApplicationStatus.COMPLETED: "Analyse terminée",
    ApplicationStatus.ERROR: "Erreur de traitement",
}


class InvalidTransitionError(ValueError):
    """Transition de statut non autorisée par la machine à états."""


def can_transition(from_status: ApplicationStatus, to_status: ApplicationStatus) -> bool:
    return to_status in _ALLOWED_TRANSITIONS.get(from_status, set())


def record_creation(db: Session, application: Application, note: str | None = None) -> None:
    """Trace le statut initial d'une candidature qui vient d'être créée (flush requis)."""
    db.add(
        ApplicationStatusEvent(
            application_id=application.id,
            from_status=None,
            to_status=application.status.value,
            note=note,
        )
    )


def transition(
    db: Session,
    application: Application,
    target: ApplicationStatus,
    note: str | None = None,
    *,
    force: bool = False,
) -> None:
    """Applique une transition autorisée et l'enregistre dans l'historique.

    ``force`` n'est utilisé que par la récupération des traitements interrompus
    (PROCESSING → ERROR), qui est elle-même une transition autorisée.
    """
    current = application.status
    if not force and not can_transition(current, target):
        raise InvalidTransitionError(f"Transition interdite: {current.value} vers {target.value}.")
    application.status = target
    db.add(
        ApplicationStatusEvent(
            application_id=application.id,
            from_status=current.value,
            to_status=target.value,
            note=note,
        )
    )
