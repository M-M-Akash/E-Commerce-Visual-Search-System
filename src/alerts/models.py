from datetime import date, datetime

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Integer,
    Text,
    false,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.alerts.constants import AlertKind
from src.database import Base, TimestampMixin, str_enum


def _encoder_version_id() -> Mapped[int]:
    return mapped_column(BigInteger, ForeignKey("encoder_version.id", ondelete="CASCADE"))


class QualityMeasurement(TimestampMixin, Base):
    """The result of one nightly check."""

    __tablename__ = "quality_measurement"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    # Unique, so two workers can't both save the check of one night.
    check_date: Mapped[date] = mapped_column(Date, unique=True)
    encoder_version_id: Mapped[int] = _encoder_version_id()
    pairs: Mapped[int] = mapped_column(Integer)  # in the whole store
    # Only from pairs that the encoder version was not trained on. No score without such pairs.
    scored_pairs: Mapped[int] = mapped_column(Integer)
    score: Mapped[float | None] = mapped_column(Float)
    worst_products: Mapped[list[int]] = mapped_column(ARRAY(BigInteger))
    # For MLflow, by chart name. `evaluate` copies them there.
    charts: Mapped[dict[str, float]] = mapped_column(JSONB)
    in_mlflow: Mapped[bool] = mapped_column(Boolean, server_default=false())


class Alert(TimestampMixin, Base):
    __tablename__ = "alert"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    kind: Mapped[AlertKind] = mapped_column(str_enum(AlertKind, "kind"))
    encoder_version_id: Mapped[int] = _encoder_version_id()
    value: Mapped[float] = mapped_column(Float)  # the next alert compares with it
    message: Mapped[str] = mapped_column(Text)
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
