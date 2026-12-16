"""record what people report about the answers

``feedback`` holds one report per row — a thumb, one to five stars, a markdown
comment, a correction, the application's tags — about a run, or about a whole
session when ``run_id`` is ``NULL``. ``feedback_attachments`` holds the images
sent with a report, such as screenshots from an internal testing tool.

Both go with their session, run or agent through the foreign keys: a comment or
a screenshot is the conversation again, and a purge that deletes the
conversation deletes them too.

``(session_id, client_key)`` is unique so that a report repeated under one key
updates its row: a vote followed by a comment stays one record, and a changed
vote is counted once. Rows without a key are never merged.

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-16

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from kavalai.db import json_column, uuid_column

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "feedback",
        sa.Column("id", uuid_column(), nullable=False),
        sa.Column("agent_id", uuid_column(), nullable=False),
        sa.Column("session_id", uuid_column(), nullable=False),
        sa.Column("run_id", uuid_column(), nullable=True),
        sa.Column("client_key", sa.TEXT(), nullable=True),
        sa.Column("vote", sa.SmallInteger(), nullable=True),
        sa.Column("rating", sa.SmallInteger(), nullable=True),
        sa.Column("comment", sa.TEXT(), nullable=True),
        sa.Column("correction", sa.TEXT(), nullable=True),
        sa.Column("tags", json_column(), nullable=True),
        sa.Column("source", sa.TEXT(), nullable=True),
        sa.Column("author", sa.TEXT(), nullable=True),
        sa.Column("metadata", json_column(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "session_id", "client_key", name="uq_feedback_session_id_client_key"
        ),
    )
    op.create_index(
        "ix_feedback_agent_id_created_at",
        "feedback",
        ["agent_id", "created_at"],
        unique=False,
    )
    op.create_index("ix_feedback_session_id", "feedback", ["session_id"], unique=False)
    op.create_index("ix_feedback_run_id", "feedback", ["run_id"], unique=False)

    op.create_table(
        "feedback_attachments",
        sa.Column("id", uuid_column(), nullable=False),
        sa.Column("feedback_id", uuid_column(), nullable=False),
        sa.Column("media_type", sa.TEXT(), nullable=False),
        sa.Column("name", sa.TEXT(), nullable=True),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("data", sa.LargeBinary(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["feedback_id"], ["feedback.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_feedback_attachments_feedback_id",
        "feedback_attachments",
        ["feedback_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_feedback_attachments_feedback_id", table_name="feedback_attachments"
    )
    op.drop_table("feedback_attachments")
    op.drop_index("ix_feedback_run_id", table_name="feedback")
    op.drop_index("ix_feedback_session_id", table_name="feedback")
    op.drop_index("ix_feedback_agent_id_created_at", table_name="feedback")
    op.drop_table("feedback")
