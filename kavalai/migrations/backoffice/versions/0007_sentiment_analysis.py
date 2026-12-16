"""project_analysis_settings, analysis_state, session_assessments

The backoffice analyses the sentiment and outcome of a project's
conversations with a model of its own choosing. The settings say whether and
how, the state holds the worker's lease (so replicas do not analyse a project
twice) and its last outcome, and the assessments are what the model
concluded, one per conversation. A conversation lives in the project's agent
database, so ``session_assessments.session_id`` has no foreign key.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-16 18:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from kavalai.db import json_column, uuid_column


# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "project_analysis_settings",
        sa.Column("project_id", uuid_column(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("model", sa.TEXT(), nullable=True),
        sa.Column("reasoning_effort", sa.TEXT(), nullable=True),
        sa.Column("idle_minutes", sa.Integer(), nullable=False),
        sa.Column("max_sessions_per_pass", sa.Integer(), nullable=False),
        sa.Column("daily_session_limit", sa.Integer(), nullable=True),
        sa.Column("instructions", sa.TEXT(), nullable=True),
        sa.Column("exclude_external_id_prefix", sa.TEXT(), nullable=True),
        sa.Column("updated_by", uuid_column(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["updated_by"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("project_id"),
    )
    op.create_table(
        "analysis_state",
        sa.Column("project_id", uuid_column(), nullable=False),
        sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column("locked_by", sa.TEXT(), nullable=True),
        sa.Column("last_pass_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_pass_sessions", sa.Integer(), nullable=True),
        sa.Column("last_error", sa.TEXT(), nullable=True),
        sa.Column("last_error_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("project_id"),
    )
    op.create_table(
        "session_assessments",
        sa.Column("id", uuid_column(), nullable=False),
        sa.Column("project_id", uuid_column(), nullable=False),
        sa.Column("agent_id", uuid_column(), nullable=True),
        sa.Column("session_id", uuid_column(), nullable=False),
        sa.Column("session_created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("sentiment", sa.TEXT(), nullable=False),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("outcome", sa.TEXT(), nullable=False),
        sa.Column("issues", json_column(), nullable=True),
        sa.Column("summary", sa.TEXT(), nullable=True),
        sa.Column("model", sa.TEXT(), nullable=False),
        sa.Column("reasoning_effort", sa.TEXT(), nullable=True),
        sa.Column("prompt_version", sa.Integer(), nullable=False),
        sa.Column("analysed_until", sa.DateTime(timezone=True), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "project_id", "session_id", name="uq_session_assessments_project_session"
        ),
    )
    op.create_index(
        "ix_session_assessments_project_created",
        "session_assessments",
        ["project_id", "session_created_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_session_assessments_project_created", table_name="session_assessments"
    )
    op.drop_table("session_assessments")
    op.drop_table("analysis_state")
    op.drop_table("project_analysis_settings")
