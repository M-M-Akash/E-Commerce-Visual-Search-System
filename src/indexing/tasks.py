"""Arq jobs. They run in the worker process (`arq src.indexing.worker.WorkerSettings`),
never in the API process.

ctx keys (set by the worker's on_startup): models, runner, qdrant, storage, redis.
"""

import hashlib
import logging
from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any
from uuid import UUID

from arq import Retry
from botocore.exceptions import BotoCoreError, ClientError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy import func

from src.catalog import service as catalog_service
from src.catalog.constants import PhotoKind, PhotoStatus
from src.database import SessionFactory
from src.indexing import service as indexing_service
from src.indexing.config import indexing_settings
from src.ml.config import ml_settings
from src.ml.exceptions import InvalidImage
from src.storage.service import ObjectNotFound, ObjectTooLarge
from src.vector_store import service as vector_store_service
from src.vector_store.config import qdrant_settings

logger = logging.getLogger(__name__)


class PhotoRejected(Exception):
    """The photo can't be used. The message is shown to the uploader."""


class PhotoGone(Exception):
    """The photo was deleted while the job was running."""


# Worth retrying: storage/Qdrant hiccups, network errors, timeouts.
TRANSIENT_ERRORS = (
    BotoCoreError,
    ClientError,
    ResponseHandlingException,
    UnexpectedResponse,
    OSError,
    TimeoutError,
)
# Retrying won't help. The message is what the uploader reads.
PERMANENT_ERRORS: dict[type[Exception], str] = {
    InvalidImage: "The file could not be read as an image",
    ObjectNotFound: "The uploaded file is missing from storage",
    ObjectTooLarge: "The file is too large",
}

# Does the kind's own work on the file and returns the columns to store.
Work = Callable[[dict[str, Any], Any, bytes], Awaitable[dict[str, Any]]]


async def _update(kind: PhotoKind, photo_id: UUID, **values: Any) -> bool:
    async with SessionFactory() as session:
        updated = await catalog_service.update_processing(session, kind, photo_id, **values)
        await session.commit()
    return updated


async def _record_failure(kind: PhotoKind, photo_id: UUID, error: str, *, will_retry: bool) -> None:
    async with SessionFactory() as session:
        await catalog_service.mark_failed(
            session, kind, photo_id, error=error, will_retry=will_retry
        )
        await session.commit()


async def _move_to_category_folder(ctx: dict[str, Any], kind: PhotoKind, photo: Any) -> None:
    """After a category change the file is still in the old category's folder."""
    old_key = photo.storage_key
    new_key = catalog_service.storage_key_for(kind, photo.category, photo.id, photo.content_type)
    if new_key == old_key:
        return
    # Copy, then point the row at the copy, then delete: the row's file always exists.
    await ctx["storage"].copy(old_key, new_key)
    if not await _update(kind, photo.id, storage_key=new_key):
        await ctx["storage"].delete(new_key)
        raise PhotoGone()
    photo.storage_key = new_key
    await ctx["storage"].delete(old_key)


async def _process(ctx: dict[str, Any], kind: PhotoKind, photo_id_str: str, work: Work) -> str:
    """Claim → download → check → `work` → store its result. Shared by both kinds."""
    photo_id = UUID(photo_id_str)
    job_try: int = ctx.get("job_try", 1)

    async with SessionFactory() as session:
        photo = await catalog_service.claim(session, kind, photo_id)
        await session.commit()
    if photo is None:
        logger.info("%s %s gone or already finished; skipping", kind, photo_id)
        return "skipped"

    try:
        data = await ctx["storage"].download(photo.storage_key, indexing_settings.MAX_IMAGE_BYTES)
        # The client sent the hash, so duplicates could be hidden behind a wrong one.
        if hashlib.sha256(data).hexdigest() != photo.sha256:
            raise PhotoRejected("The uploaded file is not the one that was announced")
        await _move_to_category_folder(ctx, kind, photo)
        values = await work(ctx, photo, data)
    except PhotoGone:
        return "deleted while processing"
    except (PhotoRejected, *PERMANENT_ERRORS) as exc:
        logger.warning("%s %s failed permanently: %r", kind, photo_id, exc)
        message = PERMANENT_ERRORS.get(type(exc), str(exc))
        await _record_failure(kind, photo_id, message, will_retry=False)
        return "failed"
    except TRANSIENT_ERRORS as exc:
        will_retry = job_try < indexing_settings.MAX_TRIES
        logger.warning(
            "%s %s try %d failed (retry=%s): %r", kind, photo_id, job_try, will_retry, exc
        )
        await _record_failure(kind, photo_id, f"{type(exc).__name__}: {exc}", will_retry=will_retry)
        if will_retry:
            raise Retry(defer=indexing_settings.RETRY_DELAY_SECONDS * job_try) from exc
        return "failed"

    if await _update(kind, photo_id, error=None, **values):
        return str(values["status"])
    if kind is PhotoKind.POSITIVES:  # don't leave an orphan point behind
        await vector_store_service.delete_images(
            ctx["qdrant"], qdrant_settings.COLLECTION, [photo_id]
        )
    return "deleted while processing"


async def _embed_positive(ctx: dict[str, Any], photo: Any, data: bytes) -> dict[str, Any]:
    """The Qdrant point is written before the row turns INDEXED, and search only shows
    INDEXED rows, so a half-finished job is never visible."""
    vector, width, height = await ctx["runner"].run(ctx["models"].embed_product_photo, data)
    await vector_store_service.upsert_image(
        ctx["qdrant"],
        qdrant_settings.COLLECTION,
        image_id=photo.id,
        vector=vector,
        category=photo.category,
        storage_key=photo.storage_key,
    )
    return {
        "status": PhotoStatus.INDEXED,
        "width": width,
        "height": height,
        "embedding_model": ml_settings.ENCODER_CHECKPOINT,
        "indexed_at": func.now(),
    }


async def _locate_anchor(ctx: dict[str, Any], photo: Any, data: bytes) -> dict[str, Any]:
    """Only the item of the product's category matters; an outfit photo shows several."""
    box, width, height = await ctx["runner"].run(ctx["models"].locate_item, data, photo.category)
    if box is None:
        raise PhotoRejected(f"No {photo.category} found in this photo")
    x1, y1, x2, y2 = box
    return {
        "status": PhotoStatus.READY,
        "width": width,
        "height": height,
        "box_x1": x1,
        "box_y1": y1,
        "box_x2": x2,
        "box_y2": y2,
    }


async def index_positive(ctx: dict[str, Any], photo_id: str) -> str:
    return await _process(ctx, PhotoKind.POSITIVES, photo_id, _embed_positive)


async def process_anchor(ctx: dict[str, Any], photo_id: str) -> str:
    return await _process(ctx, PhotoKind.ANCHORS, photo_id, _locate_anchor)


async def sweep(ctx: dict[str, Any]) -> dict[str, int]:
    """Periodic repair: queue photos whose job was lost, drop uploads never completed."""
    requeued = gave_up = abandoned = 0
    stuck_after = timedelta(minutes=indexing_settings.STUCK_AFTER_MINUTES)
    abandoned_after = timedelta(hours=indexing_settings.ABANDONED_AFTER_HOURS)
    async with SessionFactory() as session:
        for kind in PhotoKind:
            lost, waiting = await catalog_service.find_stuck(session, kind, stuck_after)
            for photo in lost:
                if photo.attempts >= indexing_settings.MAX_TRIES:
                    await catalog_service.mark_failed(
                        session,
                        kind,
                        photo.id,
                        error="Worker lost the job too many times",
                        will_retry=False,
                    )
                    gave_up += 1
                else:
                    waiting.append(photo)
            for photo in waiting:  # a no-op for photos that are simply still in the queue
                requeued += await indexing_service.enqueue_photo(ctx["redis"], kind, photo.id)

            for photo in await catalog_service.find_abandoned(session, kind, abandoned_after):
                await ctx["storage"].delete(photo.storage_key)  # in case it was uploaded anyway
                await catalog_service.delete_photo(session, kind, photo.id)
                abandoned += 1
        await session.commit()

    result = {"requeued": requeued, "gave_up": gave_up, "abandoned": abandoned}
    if any(result.values()):
        logger.info("Sweep: %s", result)
    return result
