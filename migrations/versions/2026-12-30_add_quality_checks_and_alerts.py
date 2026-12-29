"""add quality checks and alerts

Revision ID: a7c41e9b52d8
Revises: f5d28b7c3a16
Create Date: 2026-12-30 01:00:00

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a7c41e9b52d8"
down_revision: str | Sequence[str] | None = "f5d28b7c3a16"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column(name, sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False)
        for name in ("created_at", "updated_at")
    ]


def _encoder_version(table: str) -> sa.ForeignKeyConstraint:
    return sa.ForeignKeyConstraint(
        ["encoder_version_id"],
        ["encoder_version.id"],
        name=op.f(f"{table}_encoder_version_id_fkey"),
        ondelete="CASCADE",
    )


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "quality_measurement",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("check_date", sa.Date(), nullable=False),
        sa.Column("encoder_version_id", sa.BigInteger(), nullable=False),
        sa.Column("pairs", sa.Integer(), nullable=False),
        sa.Column("scored_pairs", sa.Integer(), nullable=False),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("worst_products", sa.ARRAY(sa.BigInteger()), nullable=False),
        sa.Column("charts", postgresql.JSONB(), nullable=False),
        sa.Column("in_mlflow", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        *_timestamps(),
        _encoder_version("quality_measurement"),
        sa.PrimaryKeyConstraint("id", name=op.f("quality_measurement_pkey")),
        sa.UniqueConstraint("check_date", name=op.f("quality_measurement_check_date_key")),
    )
    op.create_table(
        "alert",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column(
            "kind",
            sa.Enum(
                "quality_dropped",
                "more_pairs",
                name="kind",
                native_enum=False,
                create_constraint=True,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column("encoder_version_id", sa.BigInteger(), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("sent_at", sa.DateTime(timezone=True), nullable=True),
        *_timestamps(),
        _encoder_version("alert"),
        sa.PrimaryKeyConstraint("id", name=op.f("alert_pkey")),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("alert")
    op.drop_table("quality_measurement")
