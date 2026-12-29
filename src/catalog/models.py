from datetime import datetime
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, declared_attr, mapped_column

from src.catalog.constants import Category, PhotoStatus
from src.database import Base, TimestampMixin
from src.ml.constants import EMBEDDING_DIM
from src.vendors.models import Vendor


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
    """One colour of one item, with one positive and one anchor: a training pair."""

    __tablename__ = "product"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    vendor_id: Mapped[int] = mapped_column(ForeignKey(Vendor.id, ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[Category] = mapped_column(_str_enum(Category, "category"), index=True)


class PhotoMixin(TimestampMixin):
    """Columns shared by both kinds of photo (`sort_order`: listed first in the tables)."""

    id: Mapped[int] = mapped_column(
        BigInteger, Identity(always=True), primary_key=True, sort_order=-1
    )
    # Unique: a product has at most one photo of each kind, so its pair is never ambiguous.
    product_id: Mapped[int] = mapped_column(
        ForeignKey("product.id", ondelete="CASCADE"), unique=True, sort_order=-1
    )
    # A copy of the product's, so that duplicates can be found per vendor.
    vendor_id: Mapped[int] = mapped_column(ForeignKey(Vendor.id, ondelete="CASCADE"), sort_order=-1)
    # Always a copy of the product's category; changed only together with it.
    category: Mapped[Category] = mapped_column(
        _str_enum(Category, "category"), index=True, sort_order=-1
    )
    storage_key: Mapped[str] = mapped_column(String(512), unique=True, sort_order=-1)
    # Of the file's content, so the same photo is recognised under any file name. Also its
    # name in the bucket.
    sha256: Mapped[str] = mapped_column(String(64), sort_order=-1)
    content_type: Mapped[str] = mapped_column(String(64), sort_order=-1)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, sort_order=-1)  # null until uploaded

    @declared_attr.directive
    def __table_args__(cls) -> tuple[UniqueConstraint]:
        # Per vendor: two shops may sell the same item with the same photo.
        name = f"{cls.__tablename__}_vendor_id_sha256_key"
        return (UniqueConstraint("vendor_id", "sha256", name=name),)


class PositiveImage(PhotoMixin, Base):
    """Clean product shot. Search compares the query with `embedding` of the INDEXED rows."""

    __tablename__ = "positive_image"

    status: Mapped[PhotoStatus] = mapped_column(
        _str_enum(PhotoStatus, "status"),
        default=PhotoStatus.PENDING,
        server_default=PhotoStatus.PENDING.value,
        index=True,
    )
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    error: Mapped[str | None] = mapped_column(Text)  # why it failed, shown to the uploader
    # Set by the worker. Large, and only search needs it, so never loaded with the row.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIM), deferred=True, deferred_raiseload=True
    )
    # Which encoder produced the vector, so a model upgrade can find stale rows.
    embedding_model: Mapped[str | None] = mapped_column(String(255))
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# For nearest-neighbour search by cosine distance. One HNSW index per category, so that a
# search walks only its own category's vectors. A new category needs its index in a migration.
for _category in Category:
    Index(
        f"positive_image_embedding_{_category}_idx",
        PositiveImage.embedding,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=PositiveImage.category == _category.value,
    )
PositiveImage.__table__.append_constraint(
    CheckConstraint("status <> 'indexed' OR embedding IS NOT NULL", name="indexed_has_embedding")
)


class AnchorImage(PhotoMixin, Base):
    """The product as worn, already cropped to the item. Stored whole for training, never
    processed or embedded. Usable once `size_bytes` is set."""

    __tablename__ = "anchor_image"
