from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, timestamp_column

if TYPE_CHECKING:
    from app.models.application import Application


class ApplicationStatusEvent(Base):
    """Historique horodaté des transitions de statut d'une candidature.

    Rend observable chaque étape de la fiche (« Candidature envoyée » → « En attente de
    traitement » → « En cours de traitement » → « Analyse terminée » / « Erreur de
    traitement »), y compris les relances.
    """

    __tablename__ = "application_status_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    application_id: Mapped[int] = mapped_column(
        ForeignKey("applications.id", ondelete="CASCADE"), nullable=False, index=True
    )
    from_status: Mapped[str | None] = mapped_column(String(20))
    to_status: Mapped[str] = mapped_column(String(20), nullable=False)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = timestamp_column()
    application: Mapped["Application"] = relationship(back_populates="status_events")
