from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from src.catalog.constants import Category, PhotoStatus
from src.database import Base, TimestampMixin


def _str_enum(enum_cls: type[StrEnum], name: str) -> Enum:
    # VARCHAR + CHECK rather than a native Postgres ENUM: adding a value is a plain
    # constraint swap in a migration instead of ALTER TYPE.
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=32,
        values_callable=lambda members: [m.value for m in members],
    )


class Product(TimestampMixin, Base):
    """One colour of one item. Any anchor and any positive of the same product are a
    training pair. When vendors get accounts, `vendor_id` goes here."""

    __tablename__ = "product"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[Category] = mapped_column(_str_enum(Category, "category"), index=True)


class PhotoMixin(TimestampMixin):
    """Columns shared by both kinds of photo."""

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    product_id: Mapped[UUID] = mapped_column(
        ForeignKey("product.id", ondelete="CASCADE"), index=True
    )
    # Always a copy of the product's category; changed only together with it.
    category: Mapped[Category] = mapped_column(_str_enum(Category, "category"), index=True)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True)
    # Of the file's content, so the same photo is recognised under any file name.
    sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[PhotoStatus] = mapped_column(
        _str_enum(PhotoStatus, "status"),
        default=PhotoStatus.PENDING,
        server_default=PhotoStatus.PENDING.value,
        index=True,
    )

    content_type: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)  # null until uploaded
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    error: Mapped[str | None] = mapped_column(Text)  # why it failed, shown to the uploader


class PositiveImage(PhotoMixin, Base):
    """Clean product shot. Qdrant holds one point per INDEXED row, with point id == id,
    and can be rebuilt from this table."""

    __tablename__ = "positive_image"
    __table_args__ = (UniqueConstraint("sha256"),)  # per vendor once vendors exist

    # Which encoder produced the vector, so a model upgrade can find stale rows.
    embedding_model: Mapped[str | None] = mapped_column(String(255))
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AnchorImage(PhotoMixin, Base):
    """Someone wearing the product. Never in Qdrant. The anchor for training is the part
    inside the box: the detected item whose category is the product's."""

    __tablename__ = "anchor_image"
    # Not unique on its own: one outfit photo can be an anchor for a top, a bag and shoes.
    __table_args__ = (
        UniqueConstraint("product_id", "sha256", name="anchor_image_product_id_sha256_key"),
    )

    # In pixels of the photo (after applying its EXIF rotation); null until READY.
    box_x1: Mapped[float | None] = mapped_column(Float)
    box_y1: Mapped[float | None] = mapped_column(Float)
    box_x2: Mapped[float | None] = mapped_column(Float)
    box_y2: Mapped[float | None] = mapped_column(Float)

    @property
    def box(self) -> dict[str, float] | None:
        if self.box_x1 is None:
            return None
        return {"x1": self.box_x1, "y1": self.box_y1, "x2": self.box_x2, "y2": self.box_y2}
