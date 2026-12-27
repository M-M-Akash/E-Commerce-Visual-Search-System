from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog.constants import IMAGE_EXTENSIONS, Category, PhotoKind, PhotoStatus
from src.catalog.exceptions import DuplicatePhoto, ProductBusy
from src.catalog.models import AnchorImage, PositiveImage, Product

Photo = PositiveImage | AnchorImage

PHOTO_MODELS: dict[PhotoKind, type[Photo]] = {
    PhotoKind.POSITIVES: PositiveImage,
    PhotoKind.ANCHORS: AnchorImage,
}
# Top-level folder in the bucket.
STORAGE_FOLDERS = {PhotoKind.POSITIVES: "positive", PhotoKind.ANCHORS: "anchor"}


def storage_key_for(kind: PhotoKind, category: str, photo_id: UUID, content_type: str) -> str:
    extension = IMAGE_EXTENSIONS[content_type]
    return f"{STORAGE_FOLDERS[kind]}/{category}/{photo_id}.{extension}"


# --- Products ---------------------------------------------------------------------------


async def create_product(session: AsyncSession, *, name: str, category: Category) -> Product:
    product = Product(name=name, category=category)
    session.add(product)
    await session.flush()
    await session.refresh(product)  # load server-side defaults (timestamps)
    return product


async def get_product(session: AsyncSession, product_id: UUID) -> Product | None:
    return await session.get(Product, product_id)


async def list_products(
    session: AsyncSession, *, category: Category | None, limit: int, offset: int
) -> tuple[list[Product], int]:
    filters = [] if category is None else [Product.category == category]
    total = await session.scalar(select(func.count()).select_from(Product).where(*filters))
    rows = await session.scalars(
        select(Product)
        .where(*filters)
        .order_by(Product.created_at.desc(), Product.id)
        .limit(limit)
        .offset(offset)
    )
    return list(rows), total or 0


async def summarize(
    session: AsyncSession, product_ids: Sequence[UUID]
) -> dict[UUID, dict[str, Any]]:
    """Photo counts and the cover's storage key per product, in one query per table."""
    summaries: dict[UUID, dict[str, Any]] = {
        i: {"positives": 0, "anchors": 0, "waiting": 0, "failed": 0, "cover_key": None}
        for i in product_ids
    }
    for kind, model in PHOTO_MODELS.items():
        rows = await session.execute(
            select(
                model.product_id,
                func.count(),
                func.count().filter(
                    model.status.in_([PhotoStatus.PENDING, PhotoStatus.PROCESSING])
                ),
                func.count().filter(model.status == PhotoStatus.FAILED),
            )
            .where(model.product_id.in_(product_ids))
            .group_by(model.product_id)
        )
        for product_id, count, waiting, failed in rows:
            summaries[product_id][kind.value] = count
            summaries[product_id]["waiting"] += waiting
            summaries[product_id]["failed"] += failed
    covers = await session.execute(
        select(PositiveImage.product_id, PositiveImage.storage_key)
        .ext(distinct_on(PositiveImage.product_id))
        .where(PositiveImage.product_id.in_(product_ids), PositiveImage.size_bytes.is_not(None))
        .order_by(PositiveImage.product_id, PositiveImage.created_at)
    )
    for product_id, key in covers:
        summaries[product_id]["cover_key"] = key
    return summaries


async def lock_product(session: AsyncSession, product_id: UUID) -> None:
    """Hold off new photos of this product until the transaction ends."""
    await session.execute(select(Product.id).where(Product.id == product_id).with_for_update())


async def change_category(
    session: AsyncSession, product: Product, category: Category
) -> list[tuple[PhotoKind, UUID]]:
    """Move the product and its photos to another category. Returns the photos to queue again:
    their jobs move the file, update Qdrant and look for the anchor's item afresh."""
    await lock_product(session, product.id)
    to_queue: list[tuple[PhotoKind, UUID]] = []
    for kind, model in PHOTO_MODELS.items():
        # Locked, so a worker can't start on one between the check and the update.
        photos = await session.scalars(
            select(model).where(model.product_id == product.id).with_for_update()
        )
        for photo in photos:
            if photo.status == PhotoStatus.PROCESSING:
                raise ProductBusy()
            photo.category = category
            photo.status = PhotoStatus.PENDING
            photo.attempts = 0
            photo.error = None
            if isinstance(photo, AnchorImage):
                photo.box_x1 = photo.box_y1 = photo.box_x2 = photo.box_y2 = None
            if photo.size_bytes is not None:  # otherwise still uploading
                to_queue.append((kind, photo.id))
    product.category = category
    await session.flush()
    return to_queue


async def delete_product(session: AsyncSession, product_id: UUID) -> None:
    """Its photo rows go with it (ON DELETE CASCADE)."""
    await session.execute(delete(Product).where(Product.id == product_id))


# --- Photos -----------------------------------------------------------------------------


async def list_photos(session: AsyncSession, kind: PhotoKind, product_id: UUID) -> list[Photo]:
    model = PHOTO_MODELS[kind]
    rows = await session.scalars(
        select(model).where(model.product_id == product_id).order_by(model.created_at, model.id)
    )
    return list(rows)


async def get_photo(session: AsyncSession, kind: PhotoKind, photo_id: UUID) -> Photo | None:
    return await session.get(PHOTO_MODELS[kind], photo_id)


async def create_pending_photo(
    session: AsyncSession, kind: PhotoKind, product: Product, *, content_type: str, sha256: str
) -> Photo:
    model = PHOTO_MODELS[kind]
    # Waits for a category change or delete in progress, so the copied category is right.
    await session.refresh(product, with_for_update={"key_share": True, "read": True})

    same_file = select(model).where(model.sha256 == sha256)
    if kind is PhotoKind.ANCHORS:
        same_file = same_file.where(model.product_id == product.id)
    photo = await session.scalar(same_file.with_for_update())
    if photo is None:
        photo = model(id=uuid4(), sha256=sha256)
        session.add(photo)
    elif photo.size_bytes is not None:
        owner = await get_product(session, photo.product_id)
        raise DuplicatePhoto(f"This photo is already in '{owner.name}'" if owner else None)
    # else: an earlier upload of this file never finished, so take over its row.

    photo.product_id = product.id
    photo.category = product.category
    photo.content_type = content_type
    photo.storage_key = storage_key_for(kind, product.category, photo.id, content_type)
    photo.status = PhotoStatus.PENDING
    photo.created_at = func.now()  # a taken-over row must not be swept as abandoned
    try:
        await session.flush()
    except IntegrityError as exc:  # the same file was added at the same moment
        raise DuplicatePhoto() from exc
    await session.refresh(photo)
    return photo


async def get_indexed_by_ids(
    session: AsyncSession, photo_ids: Iterable[UUID]
) -> dict[UUID, PositiveImage]:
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


async def delete_photo(session: AsyncSession, kind: PhotoKind, photo_id: UUID) -> None:
    model = PHOTO_MODELS[kind]
    await session.execute(delete(model).where(model.id == photo_id))


# --- Processing state machine -------------------------------------------------------------
# The same for both kinds. Each transition is a single conditional UPDATE, so concurrent
# actors (API, worker, sweeper) can't move a row through an invalid transition.


async def mark_uploaded(
    session: AsyncSession, photo: Photo, *, size_bytes: int, content_type: str | None
) -> Photo:
    photo.size_bytes = size_bytes
    photo.content_type = content_type or photo.content_type
    photo.status = PhotoStatus.PENDING
    photo.error = None
    await session.flush()
    await session.refresh(photo)
    return photo


async def claim(session: AsyncSession, kind: PhotoKind, photo_id: UUID) -> Photo | None:
    """pending/failed/processing → processing, attempts + 1. None if the row is gone or
    already finished (duplicate or stale job)."""
    model = PHOTO_MODELS[kind]
    return await session.scalar(
        update(model)
        .where(
            model.id == photo_id,
            model.status.in_([PhotoStatus.PENDING, PhotoStatus.FAILED, PhotoStatus.PROCESSING]),
        )
        .values(status=PhotoStatus.PROCESSING, attempts=model.attempts + 1, error=None)
        .returning(model)
    )


async def update_processing(
    session: AsyncSession, kind: PhotoKind, photo_id: UUID, **values: Any
) -> bool:
    """Change a row the worker is processing. False if it was deleted (or reset) meanwhile."""
    model = PHOTO_MODELS[kind]
    updated = await session.scalar(
        update(model)
        .where(model.id == photo_id, model.status == PhotoStatus.PROCESSING)
        .values(**values)
        .returning(model.id)
    )
    return updated is not None


async def mark_failed(
    session: AsyncSession, kind: PhotoKind, photo_id: UUID, *, error: str, will_retry: bool
) -> None:
    """processing → pending (a retry is scheduled) or failed (gave up)."""
    await update_processing(
        session,
        kind,
        photo_id,
        status=PhotoStatus.PENDING if will_retry else PhotoStatus.FAILED,
        error=error[:2000],
    )


async def find_stuck(
    session: AsyncSession, kind: PhotoKind, older_than: timedelta
) -> tuple[list[Photo], list[Photo]]:
    """(lost, waiting): PROCESSING rows whose worker died, and uploaded PENDING rows that may
    never have been queued."""
    model = PHOTO_MODELS[kind]
    rows = await session.scalars(
        select(model).where(
            model.status.in_([PhotoStatus.PROCESSING, PhotoStatus.PENDING]),
            model.size_bytes.is_not(None),
            model.updated_at < datetime.now(UTC) - older_than,
        )
    )
    photos = list(rows)
    return (
        [p for p in photos if p.status == PhotoStatus.PROCESSING],
        [p for p in photos if p.status == PhotoStatus.PENDING],
    )


async def find_abandoned(
    session: AsyncSession, kind: PhotoKind, older_than: timedelta
) -> list[Photo]:
    """Uploads that were started long ago and never completed."""
    model = PHOTO_MODELS[kind]
    rows = await session.scalars(
        select(model).where(
            model.status == PhotoStatus.PENDING,
            model.size_bytes.is_(None),
            model.created_at < datetime.now(UTC) - older_than,
        )
    )
    return list(rows)
