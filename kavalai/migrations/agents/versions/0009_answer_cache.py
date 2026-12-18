"""store cached answers and mark the runs served from them

``cached_answers`` is the answer cache kept in the agent database: one row per
key, holding the output of a run so that a later request with the same key is
answered without walking the workflow. The key is unique, so storing an answer
again replaces its row. The table refers to nothing by foreign key — an entry's
lifetime is its ``expires_at``, not that of the conversation it was computed
in.

``runs`` gains ``cached``, set on a run whose output was served from the cache,
and ``cache_source_run_id``, the run that produced the served answer. The
second carries no foreign key for the same reason ``model_call_stats.run_id``
has none: the answer may outlive that run. Existing runs are not cached.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-18

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from kavalai.db import json_column, uuid_column

# revision identifiers, used by Alembic.
revision: str = "0009"
down_revision: Union[str, None] = "0008"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _target_schema() -> Union[str, None]:
    """The schema these ops must name explicitly.

    ``batch_alter_table`` reflects the existing table and reflection does not
    consult ``schema_translate_map``, so an ALTER against a translated schema
    has to be told where the table is. See revision 0004.
    """
    translate_map = op.get_bind().get_execution_options().get("schema_translate_map")
    return (translate_map or {}).get(None)


def upgrade() -> None:
    op.create_table(
        "cached_answers",
        sa.Column("id", uuid_column(), nullable=False),
        sa.Column("key", sa.String(length=64), nullable=False),
        sa.Column("agent_name", sa.TEXT(), nullable=False),
        sa.Column("scope", sa.TEXT(), nullable=True),
        sa.Column("fingerprint", sa.String(length=64), nullable=False),
        sa.Column("input_data", json_column(), nullable=True),
        sa.Column("output_data", json_column(), nullable=False),
        sa.Column("source_run_id", uuid_column(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("key", name="uq_cached_answers_key"),
    )
    op.create_index(
        "ix_cached_answers_agent_name_scope",
        "cached_answers",
        ["agent_name", "scope"],
        unique=False,
    )
    op.create_index(
        "ix_cached_answers_expires_at", "cached_answers", ["expires_at"], unique=False
    )

    with op.batch_alter_table("runs", schema=_target_schema()) as batch_op:
        batch_op.add_column(
            sa.Column("cached", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(
            sa.Column("cache_source_run_id", uuid_column(), nullable=True)
        )
        batch_op.create_index(
            "ix_runs_cache_source_run_id", ["cache_source_run_id"], unique=False
        )


def downgrade() -> None:
    with op.batch_alter_table("runs", schema=_target_schema()) as batch_op:
        batch_op.drop_index("ix_runs_cache_source_run_id")
        batch_op.drop_column("cache_source_run_id")
        batch_op.drop_column("cached")

    op.drop_index("ix_cached_answers_expires_at", table_name="cached_answers")
    op.drop_index("ix_cached_answers_agent_name_scope", table_name="cached_answers")
    op.drop_table("cached_answers")
