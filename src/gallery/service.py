from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.gallery.constants import IMAGE_EXTENSIONS, Category, ImageStatus
from src.gallery.models import GalleryImage


def new_storage_key(category: Category, image_id: UUID, content_type: str) -> str:
    return f"{category}/{image_id}.{IMAGE_EXTENSIONS[content_type]}"


async def create_pending_image(
    session: AsyncSession, *, category: Category, content_type: str
) -> GalleryImage:
    image_id = uuid4()
    image = GalleryImage(
        id=image_id,
        category=category,
        content_type=content_type,
        storage_key=new_storage_key(category, image_id, content_type),
        status=ImageStatus.PENDING,
    )
    session.add(image)
    await session.flush()
    await session.refresh(image)  # load server-side defaults (timestamps)
    return image


async def get_image(session: AsyncSession, image_id: UUID) -> GalleryImage | None:
    return await session.get(GalleryImage, image_id)


async def list_images(
    session: AsyncSession,
    *,
    category: Category | None,
    status: ImageStatus | None,
    limit: int,
    offset: int,
) -> tuple[list[GalleryImage], int]:
    filters = []
    if category is not None:
        filters.append(GalleryImage.category == category)
    if status is not None:
        filters.append(GalleryImage.status == status)

    total = await session.scalar(select(func.count()).select_from(GalleryImage).where(*filters))
    rows = await session.scalars(
        select(GalleryImage)
        .where(*filters)
        .order_by(GalleryImage.created_at.desc(), GalleryImage.id)
        .limit(limit)
        .offset(offset)
    )
    return list(rows), total or 0


async def get_indexed_by_ids(
    session: AsyncSession, image_ids: Iterable[UUID]
) -> dict[UUID, GalleryImage]:
    """Rows that search may show. One query for all hits of a request."""
    ids = list(set(image_ids))
    if not ids:
        return {}
    rows = await session.scalars(
        select(GalleryImage).where(
            GalleryImage.id.in_(ids), GalleryImage.status == ImageStatus.INDEXED
        )
    )
    return {row.id: row for row in rows}


async def stats(session: AsyncSession) -> tuple[int, dict[str, int], dict[str, int]]:
    # Aggregation stays in SQL.
    status_rows = await session.execute(
        select(GalleryImage.status, func.count()).group_by(GalleryImage.status)
    )
    category_rows = await session.execute(
        select(GalleryImage.category, func.count()).group_by(GalleryImage.category)
    )
    by_status = {status: count for status, count in status_rows}
    by_category = {category: count for category, count in category_rows}
    return sum(by_status.values()), by_status, by_category


# --- Indexing state machine ------------------------------------------------------------
# Each transition is a single conditional UPDATE, so concurrent actors (API, worker,
# sweeper) can't move a row through an invalid transition.


async def mark_uploaded(
    session: AsyncSession, image: GalleryImage, *, size_bytes: int, content_type: str | None
) -> GalleryImage:
    image.size_bytes = size_bytes
    image.content_type = content_type or image.content_type
    image.status = ImageStatus.PENDING
    image.error = None
    await session.flush()
    await session.refresh(image)
    return image


async def claim_for_indexing(session: AsyncSession, image_id: UUID) -> GalleryImage | None:
    """pending/failed/processing → processing, attempts + 1. None if the row is gone or
    already indexed (duplicate or stale job)."""
    return await session.scalar(
        update(GalleryImage)
        .where(
            GalleryImage.id == image_id,
            GalleryImage.status.in_(
                [ImageStatus.PENDING, ImageStatus.FAILED, ImageStatus.PROCESSING]
            ),
        )
        .values(
            status=ImageStatus.PROCESSING,
            attempts=GalleryImage.attempts + 1,
            error=None,
        )
        .returning(GalleryImage)
    )


async def mark_indexed(
    session: AsyncSession, image_id: UUID, *, width: int, height: int, embedding_model: str
) -> bool:
    """processing → indexed. False if the row was deleted (or reset) meanwhile."""
    updated = await session.scalar(
        update(GalleryImage)
        .where(GalleryImage.id == image_id, GalleryImage.status == ImageStatus.PROCESSING)
        .values(
            status=ImageStatus.INDEXED,
            width=width,
            height=height,
            embedding_model=embedding_model,
            indexed_at=func.now(),
            error=None,
        )
        .returning(GalleryImage.id)
    )
    return updated is not None


async def mark_failed(
    session: AsyncSession, image_id: UUID, *, error: str, will_retry: bool
) -> None:
    """processing → pending (a retry is scheduled) or failed (gave up)."""
    await session.execute(
        update(GalleryImage)
        .where(GalleryImage.id == image_id, GalleryImage.status == ImageStatus.PROCESSING)
        .values(
            status=ImageStatus.PENDING if will_retry else ImageStatus.FAILED,
            error=error[:2000],
        )
    )


async def delete_image(session: AsyncSession, image_id: UUID) -> None:
    await session.execute(delete(GalleryImage).where(GalleryImage.id == image_id))


async def find_stuck(session: AsyncSession, older_than: timedelta) -> list[GalleryImage]:
    cutoff = datetime.now(UTC) - older_than
    rows = await session.scalars(
        select(GalleryImage).where(
            GalleryImage.status == ImageStatus.PROCESSING, GalleryImage.updated_at < cutoff
        )
    )
    return list(rows)


async def find_abandoned(session: AsyncSession, older_than: timedelta) -> list[GalleryImage]:
    """Never completed: pending, never attempted, created long ago."""
    cutoff = datetime.now(UTC) - older_than
    rows = await session.scalars(
        select(GalleryImage).where(
            GalleryImage.status == ImageStatus.PENDING,
            GalleryImage.attempts == 0,
            GalleryImage.size_bytes.is_(None),
            GalleryImage.created_at < cutoff,
        )
    )
    return list(rows)
