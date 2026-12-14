"""Historique des statuts et listes de compétences séparées.

Migration purement additive : aucune table ni colonne existante n'est supprimée ou
modifiée. L'historique est initialisé avec le statut courant de chaque candidature.

Revision ID: 20261204_0008
Revises: 20261129_0007
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261204_0008"
down_revision: str | None = "20261129_0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "application_status_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "application_id",
            sa.Integer(),
            sa.ForeignKey(
                "applications.id",
                ondelete="CASCADE",
                name="fk_application_status_events_application_id_applications",
            ),
            nullable=False,
        ),
        sa.Column("from_status", sa.String(20)),
        sa.Column("to_status", sa.String(20), nullable=False),
        sa.Column("note", sa.Text()),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index(
        "ix_application_status_events_application_id",
        "application_status_events",
        ["application_id"],
    )
    # Historique initial : statut courant de chaque candidature existante (aucune perte).
    op.execute(
        "INSERT INTO application_status_events (application_id, from_status, to_status, "
        "note, created_at) SELECT id, NULL, CAST(status AS VARCHAR(20)), "
        "'Statut existant lors de la migration 0008', applied_at FROM applications"
    )
    op.add_column(
        "analysis_results",
        sa.Column("skill_breakdown", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
    )
    op.alter_column("analysis_results", "skill_breakdown", server_default=None)


def downgrade() -> None:
    op.drop_column("analysis_results", "skill_breakdown")
    op.drop_index(
        "ix_application_status_events_application_id", table_name="application_status_events"
    )
    op.drop_table("application_status_events")
