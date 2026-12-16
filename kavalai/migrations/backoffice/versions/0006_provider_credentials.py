"""provider_credentials

Model-provider keys and settings stored per project, for the model calls the
backoffice makes itself (the sentiment analysis of conversations). A key is
sealed with AES-256-GCM under ``KAVALAI_BO_ENCRYPTION_KEY`` (see
``kavalai.backoffice.secrets``): the table holds the id of the key that sealed
it, the nonce and the ciphertext, never the key. ``options`` holds the
settings that are not secret, such as a base URL.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-16 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from kavalai.db import json_column, uuid_column


# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "provider_credentials",
        sa.Column("id", uuid_column(), nullable=False),
        sa.Column("project_id", uuid_column(), nullable=False),
        sa.Column("provider", sa.TEXT(), nullable=False),
        sa.Column("key_id", sa.TEXT(), nullable=True),
        sa.Column("nonce", sa.LargeBinary(), nullable=True),
        sa.Column("ciphertext", sa.LargeBinary(), nullable=True),
        sa.Column("options", json_column(), nullable=True),
        sa.Column("updated_by", uuid_column(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["updated_by"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "project_id", "provider", name="uq_provider_credentials_project_id_provider"
        ),
    )


def downgrade() -> None:
    op.drop_table("provider_credentials")
