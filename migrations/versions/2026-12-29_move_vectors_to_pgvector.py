"""move vectors to pgvector

Revision ID: b7c4e1a95d20
Revises: 134f0d9ce9aa
Create Date: 2026-12-29 10:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "b7c4e1a95d20"
down_revision: str | Sequence[str] | None = "134f0d9ce9aa"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.add_column("positive_image", sa.Column("embedding", Vector(128), nullable=True))
    # Rows indexed earlier have no embedding here yet: the worker's sweep redoes them.
    op.execute("UPDATE positive_image SET status = 'pending' WHERE status = 'indexed'")
    op.create_check_constraint(
        op.f("positive_image_indexed_has_embedding_check"),
        "positive_image",
        "status <> 'indexed' OR embedding IS NOT NULL",
    )
    op.create_index(
        "positive_image_embedding_idx",
        "positive_image",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("positive_image_embedding_idx", table_name="positive_image")
    op.drop_constraint(
        op.f("positive_image_indexed_has_embedding_check"), "positive_image", type_="check"
    )
    op.drop_column("positive_image", "embedding")
    op.execute("DROP EXTENSION vector")
