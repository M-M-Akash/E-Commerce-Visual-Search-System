from datetime import datetime

from sqlalchemy import (
    ARRAY,
    BigInteger,
    DateTime,
    Float,
    Identity,
    Index,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, TimestampMixin, str_enum
from src.encoders.constants import Slot, VersionState


class EncoderVersion(TimestampMixin, Base):
    """A last layer for the encoder. The rest of the encoder is the same in every version."""

    __tablename__ = "encoder_version"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    state: Mapped[VersionState] = mapped_column(str_enum(VersionState, "state"))
    slot: Mapped[Slot] = mapped_column(str_enum(Slot, "slot"))
    # A safetensors file. Null for the published layer, which comes with the model files.
    layer: Mapped[bytes | None] = mapped_column(LargeBinary, deferred=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    label: Mapped[str | None] = mapped_column(String(32))
    # Product ids. A model looks better than it is on these.
    trained_on: Mapped[list[int]] = mapped_column(ARRAY(BigInteger), server_default="{}")
    min_score: Mapped[float | None] = mapped_column(Float)  # null: SEARCH_MIN_SCORE
    error: Mapped[str | None] = mapped_column(Text)  # the last photo that could not be embedded
    live_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index(
            "encoder_version_one_per_state_idx",
            "state",
            unique=True,
            postgresql_where=state != VersionState.RETIRED.value,
        ),
    )
