"""record the input tokens a model call wrote to the prompt cache

``model_call_stats`` gains ``cache_write_prompt_tokens``. A provider's prompt
cache has two sides: input read from it is billed at a fraction of fresh
input, and input written to it is billed at a premium by the providers that
charge for the write. Only the read side was recorded
(``cached_prompt_tokens``), so a prompt that is written on every call and
never read — which costs more than no caching at all — looked the same as a
healthy one.

The column is nullable and not backfilled: providers that report no write
count leave it ``NULL``, as do rows written before this revision.

From this revision on, ``prompt_tokens`` of an Anthropic call is the whole
input. Earlier rows hold only the part that was neither read from nor written
to the cache, and their ``cached_prompt_tokens`` holds reads and writes
together; both were zero unless a caller had enabled caching itself, because
the Anthropic client did not request it.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-18

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008"
down_revision: Union[str, None] = "0007"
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
    with op.batch_alter_table("model_call_stats", schema=_target_schema()) as batch_op:
        batch_op.add_column(
            sa.Column("cache_write_prompt_tokens", sa.Integer(), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("model_call_stats", schema=_target_schema()) as batch_op:
        batch_op.drop_column("cache_write_prompt_tokens")
