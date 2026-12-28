from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from qdrant_client import AsyncQdrantClient
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog.constants import IMAGE_EXTENSIONS, Category, PhotoKind, PhotoStatus
from src.catalog.exceptions import DuplicatePhoto, PhotoExists, ProductBusy
from src.catalog.models import AnchorImage, PositiveImage, Product
from src.storage.service import ObjectStorage
from src.vector_store import service as vector_store_service
from src.vector_store.config import qdrant_settings

Photo = PositiveImage | AnchorImage

PHOTO_MODELS: dict[PhotoKind, type[Photo]] = {
    PhotoKind.POSITIVE: PositiveImage,
    PhotoKind.ANCHOR: AnchorImage,
}


def storage_key_for(
    kind: PhotoKind, category: str, vendor_id: int, sha256: str, content_type: str
) -> str:
    """Files are named after their content, per vendor so that no two share a file. The same
    photo added again gets the same name, so a file must be deleted before its row's deletion
    is committed, never later."""
    return f"{kind}/{category}/{vendor_id}/{sha256}.{IMAGE_EXTENSIONS[content_type]}"


def current_storage_key(kind: PhotoKind, photo: Photo) -> str:
    """Where the file belongs. Differs from `storage_key` after a category change."""
    return storage_key_for(kind, photo.category, photo.vendor_id, photo.sha256, photo.content_type)


# --- Products ---------------------------------------------------------------------------


async def create_product(
    session: AsyncSession, *, vendor_id: int, name: str, category: Category
) -> Product:
    product = Product(vendor_id=vendor_id, name=name, category=category)
    session.add(product)
    await session.flush()
    await session.refresh(product)  # load server-side defaults (timestamps)
    return product


async def get_product(session: AsyncSession, product_id: int, vendor_id: int) -> Product | None:
    """None as well if it belongs to another vendor."""
    return await session.scalar(
        select(Product).where(Product.id == product_id, Product.vendor_id == vendor_id)
    )


async def list_products(
    session: AsyncSession, *, vendor_id: int, category: Category | None, limit: int, offset: int
) -> tuple[list[Product], int]:
    filters = [Product.vendor_id == vendor_id]
    if category is not None:
        filters.append(Product.category == category)
    total = await session.scalar(select(func.count()).select_from(Product).where(*filters))
    rows = await session.scalars(
        select(Product).where(*filters).order_by(Product.id.desc()).limit(limit).offset(offset)
    )
    return list(rows), total or 0


async def list_all_products(session: AsyncSession, vendor_id: int) -> list[Product]:
    rows = await session.scalars(
        select(Product).where(Product.vendor_id == vendor_id).order_by(Product.id)
    )
    return list(rows)


async def lock_product(session: AsyncSession, product: Product) -> None:
    """Hold off new photos of this product until the transaction ends."""
    await session.refresh(product, with_for_update=True)


async def change_category(
    session: AsyncSession, product: Product, category: Category
) -> dict[PhotoKind, Photo]:
    """Give a locked product and its photos another category. Returns the photos, locked too;
    their files are still in the old folder."""
    photos = await get_photos(session, [product.id], lock=True)
    positive = photos[product.id].get(PhotoKind.POSITIVE)
    if positive and positive.status == PhotoStatus.PROCESSING:
        raise ProductBusy()  # its job would write the old category to Qdrant
    product.category = category
    for photo in photos[product.id].values():
        photo.category = category
    await session.flush()
    return photos[product.id]


async def remove_product(
    session: AsyncSession, storage: ObjectStorage, qdrant: AsyncQdrantClient, product: Product
) -> None:
    """The vector, the rows and the files. The caller commits."""
    await lock_product(session, product)
    photos = (await get_photos(session, [product.id]))[product.id]
    # Index first: a row without a point is harmless, and a worker that finishes later sees
    # no row and removes its own point. Files last, but before the commit: the uncommitted
    # row blocks adding the same photo again, and if storage fails the delete can be retried.
    if positive := photos.get(PhotoKind.POSITIVE):
        await vector_store_service.delete_image(qdrant, qdrant_settings.COLLECTION, positive.id)
    # The photo rows go with it (ON DELETE CASCADE).
    await session.execute(delete(Product).where(Product.id == product.id))
    for photo in photos.values():
        await storage.delete(photo.storage_key)


# --- Photos -----------------------------------------------------------------------------


async def get_photos(
    session: AsyncSession, product_ids: Sequence[int], *, lock: bool = False
) -> dict[int, dict[PhotoKind, Photo]]:
    """The photos of each product, in one query per kind."""
    photos: dict[int, dict[PhotoKind, Photo]] = {product_id: {} for product_id in product_ids}
    for kind, model in PHOTO_MODELS.items():
        query = select(model).where(model.product_id.in_(product_ids))
        query = query.execution_options(populate_existing=True)  # never a stale copy
        if lock:
            query = query.with_for_update()
        for photo in await session.scalars(query):
            photos[photo.product_id][kind] = photo
    return photos


async def get_photo(session: AsyncSession, kind: PhotoKind, product_id: int) -> Photo | None:
    model = PHOTO_MODELS[kind]
    return await session.scalar(select(model).where(model.product_id == product_id))


async def create_pending_photo(
    session: AsyncSession, kind: PhotoKind, product: Product, *, content_type: str, sha256: str
) -> tuple[Photo, set[str]]:
    """Returns the new photo and the files of unfinished uploads it replaces."""
    model = PHOTO_MODELS[kind]
    # Waits for a category change or delete in progress, so the copied category is right.
    await session.refresh(product, with_for_update={"key_share": True, "read": True})

    storage_key = storage_key_for(kind, product.category, product.vendor_id, sha256, content_type)
    in_the_way = await session.scalars(
        select(model)
        .where(
            model.vendor_id == product.vendor_id,  # never tells one vendor about another's photo
            or_(model.product_id == product.id, model.sha256 == sha256),
        )
        .with_for_update()
    )
    replaced = set()
    for other in in_the_way.all():
        if other.size_bytes is None:  # an earlier upload that never finished
            replaced.add(other.storage_key)
            await delete_photo(session, other)
        elif other.product_id == product.id:
            raise PhotoExists(kind)
        else:
            owner = await get_product(session, other.product_id, product.vendor_id)
            raise DuplicatePhoto(f"This photo is already in '{owner.name}'" if owner else None)

    photo = model(
        product_id=product.id,
        vendor_id=product.vendor_id,
        category=product.category,
        storage_key=storage_key,
        sha256=sha256,
        content_type=content_type,
    )
    session.add(photo)
    try:
        await session.flush()
    except IntegrityError as exc:  # another request added one at the same moment
        raise DuplicatePhoto() from exc
    await session.refresh(photo)
    return photo, replaced - {storage_key}


async def get_indexed_by_ids(
    session: AsyncSession, photo_ids: Iterable[int]
) -> dict[int, PositiveImage]:
    """Rows that search may show. One query for all hits of a request."""
    ids = list(set(photo_ids))
    if not ids:
        return {}
    rows = await session.scalars(
        select(PositiveImage).where(
            PositiveImage.id.in_(ids), PositiveImage.status == PhotoStatus.INDEXED
        )
    )
    return {row.id: row for row in rows}


async def delete_photo(session: AsyncSession, photo: Photo) -> None:
    model = type(photo)
    await session.execute(delete(model).where(model.id == photo.id))


async def mark_uploaded(
    session: AsyncSession, photo: Photo, *, size_bytes: int, storage_key: str
) -> None:
    photo.size_bytes = size_bytes
    photo.storage_key = storage_key
    if isinstance(photo, PositiveImage):
        photo.status = PhotoStatus.PENDING
        photo.error = None
    await session.flush()
    await session.refresh(photo)


async def find_abandoned(
    session: AsyncSession, kind: PhotoKind, older_than: timedelta
) -> list[Photo]:
    """Uploads that were started long ago and never completed. Locked, so that one can't be
    completed while it is being removed."""
    model = PHOTO_MODELS[kind]
    rows = await session.scalars(
        select(model)
        .where(model.size_bytes.is_(None), model.created_at < datetime.now(UTC) - older_than)
        .with_for_update(skip_locked=True)
    )
    return list(rows)


# --- Processing state machine of positives --------------------------------------------------
# Each transition is a single conditional UPDATE, so concurrent actors (API, worker, sweeper)
# can't move a row through an invalid transition.


async def claim(session: AsyncSession, photo_id: int) -> PositiveImage | None:
    """pending/failed/processing → processing, attempts + 1. None if the row is gone or
    already finished (duplicate or stale job)."""
    return await session.scalar(
        update(PositiveImage)
        .where(PositiveImage.id == photo_id, PositiveImage.status != PhotoStatus.INDEXED)
        .values(status=PhotoStatus.PROCESSING, attempts=PositiveImage.attempts + 1, error=None)
        .returning(PositiveImage)
    )


async def update_processing(session: AsyncSession, photo_id: int, **values: Any) -> bool:
    """Change a row the worker is processing. False if it was deleted meanwhile."""
    updated = await session.scalar(
        update(PositiveImage)
        .where(PositiveImage.id == photo_id, PositiveImage.status == PhotoStatus.PROCESSING)
        .values(**values)
        .returning(PositiveImage.id)
    )
    return updated is not None


async def mark_failed(
    session: AsyncSession, photo_id: int, *, error: str, will_retry: bool
) -> None:
    """processing → pending (a retry is scheduled) or failed (gave up)."""
    await update_processing(
        session,
        photo_id,
        status=PhotoStatus.PENDING if will_retry else PhotoStatus.FAILED,
        error=error[:2000],
    )


async def find_stuck(
    session: AsyncSession, older_than: timedelta
) -> tuple[list[PositiveImage], list[PositiveImage]]:
    """(lost, waiting): PROCESSING rows whose worker died, and uploaded PENDING rows that may
    never have been queued."""
    rows = await session.scalars(
        select(PositiveImage).where(
            PositiveImage.status.in_([PhotoStatus.PROCESSING, PhotoStatus.PENDING]),
            PositiveImage.size_bytes.is_not(None),
            PositiveImage.updated_at < datetime.now(UTC) - older_than,
        )
    )
    photos = list(rows)
    return (
        [p for p in photos if p.status == PhotoStatus.PROCESSING],
        [p for p in photos if p.status == PhotoStatus.PENDING],
    )
