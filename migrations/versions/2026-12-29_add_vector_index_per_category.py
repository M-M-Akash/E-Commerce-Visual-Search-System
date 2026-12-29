"""add vector index per category

Revision ID: e3a9d2c6f481
Revises: b7c4e1a95d20
Create Date: 2026-12-29 12:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e3a9d2c6f481"
down_revision: str | Sequence[str] | None = "b7c4e1a95d20"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CATEGORIES = ("bag", "bottom", "dress", "hat", "outer", "shoes", "top")


def _create_index(name: str, where: sa.TextClause | None = None) -> None:
    op.create_index(
        name,
        "positive_image",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=where,
    )


def upgrade() -> None:
    """Upgrade schema."""
    for category in CATEGORIES:
        _create_index(
            f"positive_image_embedding_{category}_idx", sa.text(f"category = '{category}'")
        )
    op.drop_index("positive_image_embedding_idx", table_name="positive_image")


def downgrade() -> None:
    """Downgrade schema."""
    _create_index("positive_image_embedding_idx")
    for category in CATEGORIES:
        op.drop_index(f"positive_image_embedding_{category}_idx", table_name="positive_image")
