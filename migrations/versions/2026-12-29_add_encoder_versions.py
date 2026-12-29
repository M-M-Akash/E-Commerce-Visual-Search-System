"""add encoder versions

Revision ID: f5d28b7c3a16
Revises: e3a9d2c6f481
Create Date: 2026-12-29 21:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "f5d28b7c3a16"
down_revision: str | Sequence[str] | None = "e3a9d2c6f481"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CATEGORIES = ("bag", "bottom", "dress", "hat", "outer", "shoes", "top")
STATES = ("preparing", "live", "previous", "retired")
CHECK = op.f("positive_image_indexed_has_embedding_check")
ENCODER = "yainage90/fashion-image-feature-extractor"


def _strings(name: str, values: Sequence[str]) -> sa.Enum:
    return sa.Enum(*values, name=name, native_enum=False, create_constraint=True, length=32)


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "encoder_version",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("state", _strings("state", STATES), nullable=False),
        sa.Column("slot", _strings("slot", ("a", "b")), nullable=False),
        sa.Column("layer", sa.LargeBinary(), nullable=True),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=True),
        sa.Column("label", sa.String(length=32), nullable=True),
        sa.Column("trained_on", sa.ARRAY(sa.BigInteger()), server_default="{}", nullable=False),
        sa.Column("min_score", sa.Float(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("live_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("encoder_version_pkey")),
    )
    op.create_index(
        "encoder_version_one_per_state_idx",
        "encoder_version",
        ["state"],
        unique=True,
        postgresql_where=sa.text("state <> 'retired'"),
    )
    # Version 1: the published encoder, which made all vectors so far. They are kept.
    op.execute("INSERT INTO encoder_version (state, slot, live_at) VALUES ('live', 'a', now())")

    op.alter_column("positive_image", "embedding", new_column_name="embedding_a")
    op.add_column("positive_image", sa.Column("embedding_b", Vector(128), nullable=True))
    for slot in "ab":
        column = f"embedding_{slot}_version"
        op.add_column("positive_image", sa.Column(column, sa.BigInteger(), nullable=True))
        op.create_foreign_key(
            op.f(f"positive_image_{column}_fkey"),
            "positive_image",
            "encoder_version",
            [column],
            ["id"],
        )
    op.execute("UPDATE positive_image SET embedding_a_version = 1 WHERE embedding_a IS NOT NULL")
    op.drop_column("positive_image", "embedding_model")

    op.drop_constraint(CHECK, "positive_image", type_="check")
    op.create_check_constraint(
        CHECK,
        "positive_image",
        "status <> 'indexed' OR embedding_a IS NOT NULL OR embedding_b IS NOT NULL",
    )
    for category in CATEGORIES:
        op.execute(
            f"ALTER INDEX positive_image_embedding_{category}_idx "
            f"RENAME TO positive_image_embedding_a_{category}_idx"
        )
        op.create_index(
            f"positive_image_embedding_b_{category}_idx",
            "positive_image",
            ["embedding_b"],
            postgresql_using="hnsw",
            postgresql_ops={"embedding_b": "vector_cosine_ops"},
            postgresql_where=sa.text(f"category = '{category}'"),
        )


def downgrade() -> None:
    """Downgrade schema."""
    live = op.get_bind().scalar(sa.text("SELECT id FROM encoder_version WHERE state = 'live'"))
    if live != 1:
        raise RuntimeError("The older code only knows version 1. Go back to it before downgrading.")
    for category in CATEGORIES:
        op.drop_index(f"positive_image_embedding_b_{category}_idx", table_name="positive_image")
        op.execute(
            f"ALTER INDEX positive_image_embedding_a_{category}_idx "
            f"RENAME TO positive_image_embedding_{category}_idx"
        )
    op.drop_constraint(CHECK, "positive_image", type_="check")
    op.add_column("positive_image", sa.Column("embedding_model", sa.String(255), nullable=True))
    op.execute(
        f"UPDATE positive_image SET embedding_model = '{ENCODER}' WHERE embedding_a IS NOT NULL"
    )
    for slot in "ab":
        op.drop_column("positive_image", f"embedding_{slot}_version")
    op.drop_column("positive_image", "embedding_b")
    op.alter_column("positive_image", "embedding_a", new_column_name="embedding")
    op.create_check_constraint(
        CHECK, "positive_image", "status <> 'indexed' OR embedding IS NOT NULL"
    )
    op.drop_table("encoder_version")
