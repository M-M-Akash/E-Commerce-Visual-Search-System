from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import BigInteger, DateTime, Enum, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, TimestampMixin
from src.gallery.constants import Category, ImageStatus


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


class GalleryImage(TimestampMixin, Base):
    """Source of truth for gallery images. Qdrant holds one point per INDEXED row,
    with point id == gallery_image.id, and can be rebuilt from this table."""

    __tablename__ = "gallery_image"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True)
    category: Mapped[Category] = mapped_column(_str_enum(Category, "category"), index=True)
    status: Mapped[ImageStatus] = mapped_column(
        _str_enum(ImageStatus, "status"),
        default=ImageStatus.PENDING,
        server_default=ImageStatus.PENDING.value,
        index=True,
    )

    content_type: Mapped[str | None] = mapped_column(String(64))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)

    # Which encoder produced the vector, so a model upgrade can find stale rows.
    embedding_model: Mapped[str | None] = mapped_column(String(255))
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    error: Mapped[str | None] = mapped_column(Text)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
