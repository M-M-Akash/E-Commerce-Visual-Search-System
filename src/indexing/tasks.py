"""Arq jobs. They run in the worker process (`arq src.indexing.worker.WorkerSettings`),
never in the API process.

ctx keys (set by the worker's on_startup): models, runner, qdrant, storage, redis.
"""

import hashlib
import logging
from datetime import timedelta
from typing import Any

from arq import Retry
from botocore.exceptions import BotoCoreError, ClientError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy import func

from src.catalog import service as catalog_service
from src.catalog.constants import PhotoKind, PhotoStatus
from src.catalog.models import PositiveImage
from src.database import SessionFactory
from src.indexing import service as indexing_service
from src.indexing.config import indexing_settings
from src.ml.config import ml_settings
from src.ml.exceptions import InvalidImage
from src.storage.service import ObjectNotFound, ObjectTooLarge
from src.vector_store import service as vector_store_service
from src.vector_store.config import qdrant_settings

logger = logging.getLogger(__name__)


class HashMismatch(Exception):
    pass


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
    HashMismatch: "The uploaded file is not the one that was announced",
}


async def _record_failure(photo_id: int, error: str, *, will_retry: bool) -> None:
    async with SessionFactory() as session:
        await catalog_service.mark_failed(session, photo_id, error=error, will_retry=will_retry)
        await session.commit()


async def _embed(ctx: dict[str, Any], photo: PositiveImage) -> dict[str, Any]:
    """Download, check, embed and write the Qdrant point. Returns the columns to store.

    The point is written before the row turns INDEXED, and search only shows INDEXED rows,
    so a half-finished job is never visible."""
    data = await ctx["storage"].download(photo.storage_key, indexing_settings.MAX_IMAGE_BYTES)
    # The client sent the hash, so duplicates could be hidden behind a wrong one.
    if hashlib.sha256(data).hexdigest() != photo.sha256:
        raise HashMismatch()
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
        "error": None,
        "embedding_model": ml_settings.ENCODER_CHECKPOINT,
        "indexed_at": func.now(),
    }


async def index_positive(ctx: dict[str, Any], photo_id: int) -> str:
    job_try: int = ctx.get("job_try", 1)

    async with SessionFactory() as session:
        photo = await catalog_service.claim(session, photo_id)
        await session.commit()
    if photo is None:
        logger.info("Positive %s gone or already finished; skipping", photo_id)
        return "skipped"

    try:
        values = await _embed(ctx, photo)
    except tuple(PERMANENT_ERRORS) as exc:
        logger.warning("Positive %s failed permanently: %r", photo_id, exc)
        await _record_failure(photo_id, PERMANENT_ERRORS[type(exc)], will_retry=False)
        return "failed"
    except TRANSIENT_ERRORS as exc:
        will_retry = job_try < indexing_settings.MAX_TRIES
        logger.warning(
            "Positive %s try %d failed (retry=%s): %r", photo_id, job_try, will_retry, exc
        )
        await _record_failure(photo_id, f"{type(exc).__name__}: {exc}", will_retry=will_retry)
        if will_retry:
            raise Retry(defer=indexing_settings.RETRY_DELAY_SECONDS * job_try) from exc
        return "failed"

    async with SessionFactory() as session:
        updated = await catalog_service.update_processing(session, photo_id, **values)
        await session.commit()
    if not updated:  # deleted meanwhile: don't leave an orphan point behind
        await vector_store_service.delete_image(ctx["qdrant"], qdrant_settings.COLLECTION, photo_id)
        return "deleted while processing"
    return str(PhotoStatus.INDEXED)


async def sweep(ctx: dict[str, Any]) -> dict[str, int]:
    """Periodic repair: queue positives whose job was lost, drop uploads never completed."""
    requeued = gave_up = abandoned = 0
    stuck_after = timedelta(minutes=indexing_settings.STUCK_AFTER_MINUTES)
    abandoned_after = timedelta(hours=indexing_settings.ABANDONED_AFTER_HOURS)
    async with SessionFactory() as session:
        lost, waiting = await catalog_service.find_stuck(session, stuck_after)
        for photo in lost:
            if photo.attempts >= indexing_settings.MAX_TRIES:
                await catalog_service.mark_failed(
                    session, photo.id, error="Worker lost the job too many times", will_retry=False
                )
                gave_up += 1
            else:
                waiting.append(photo)
        for photo in waiting:  # a no-op for photos that are simply still in the queue
            requeued += await indexing_service.enqueue_positive(ctx["redis"], photo.id)

        for kind in PhotoKind:
            for photo in await catalog_service.find_abandoned(session, kind, abandoned_after):
                # Row first: it stays locked, so the same file can't be added in between.
                await catalog_service.delete_photo(session, photo)
                await ctx["storage"].delete(photo.storage_key)  # in case it was uploaded anyway
                abandoned += 1
        await session.commit()

    result = {"requeued": requeued, "gave_up": gave_up, "abandoned": abandoned}
    if any(result.values()):
        logger.info("Sweep: %s", result)
    return result
