"""Arq jobs. They run in the worker process (`arq src.indexing.worker.WorkerSettings`),
never in the API process.

ctx keys (set by the worker's on_startup): models, runner, qdrant, storage, redis.
"""

import logging
from datetime import timedelta
from typing import Any
from uuid import UUID

from arq import Retry
from botocore.exceptions import BotoCoreError, ClientError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from src.database import SessionFactory
from src.gallery import service as gallery_service
from src.indexing import service as indexing_service
from src.indexing.config import indexing_settings
from src.ml.config import ml_settings
from src.ml.exceptions import InvalidImage
from src.storage.service import ObjectNotFound, ObjectTooLarge
from src.vector_store import service as vector_store_service
from src.vector_store.config import qdrant_settings

logger = logging.getLogger(__name__)

# Worth retrying: storage/Qdrant hiccups, network errors, timeouts.
TRANSIENT_ERRORS = (
    BotoCoreError,
    ClientError,
    ResponseHandlingException,
    UnexpectedResponse,
    OSError,
    TimeoutError,
)
# Retrying won't help: bad file, missing upload, too big.
PERMANENT_ERRORS = (InvalidImage, ObjectNotFound, ObjectTooLarge)


async def _record_failure(image_id: UUID, error: str, *, will_retry: bool) -> None:
    async with SessionFactory() as session:
        await gallery_service.mark_failed(session, image_id, error=error, will_retry=will_retry)
        await session.commit()


async def index_image(ctx: dict[str, Any], image_id_str: str) -> str:
    """Download → embed → upsert to Qdrant → mark INDEXED.

    Ordering matters: the Qdrant point is written before the row turns INDEXED, and
    search only shows INDEXED rows, so a half-finished job is never visible.
    """
    image_id = UUID(image_id_str)
    job_try: int = ctx.get("job_try", 1)

    async with SessionFactory() as session:
        image = await gallery_service.claim_for_indexing(session, image_id)
        await session.commit()
    if image is None:
        logger.info("Image %s gone or already indexed; skipping", image_id)
        return "skipped"

    try:
        data = await ctx["storage"].download(image.storage_key, indexing_settings.MAX_IMAGE_BYTES)
        vector, width, height = await ctx["runner"].run(ctx["models"].embed_gallery_image, data)
        await vector_store_service.upsert_image(
            ctx["qdrant"],
            qdrant_settings.COLLECTION,
            image_id=image_id,
            vector=vector,
            category=image.category,
            storage_key=image.storage_key,
        )
    except PERMANENT_ERRORS as exc:
        logger.warning("Image %s failed permanently: %r", image_id, exc)
        await _record_failure(image_id, f"{type(exc).__name__}: {exc}", will_retry=False)
        return "failed"
    except TRANSIENT_ERRORS as exc:
        will_retry = job_try < indexing_settings.MAX_TRIES
        logger.warning("Image %s try %d failed (retry=%s): %r", image_id, job_try, will_retry, exc)
        await _record_failure(image_id, f"{type(exc).__name__}: {exc}", will_retry=will_retry)
        if will_retry:
            raise Retry(defer=indexing_settings.RETRY_DELAY_SECONDS * job_try) from exc
        return "failed"

    async with SessionFactory() as session:
        indexed = await gallery_service.mark_indexed(
            session,
            image_id,
            width=width,
            height=height,
            embedding_model=ml_settings.ENCODER_CHECKPOINT,
        )
        await session.commit()
    if not indexed:
        # Deleted while we were embedding: don't leave an orphan point behind.
        await vector_store_service.delete_images(
            ctx["qdrant"], qdrant_settings.COLLECTION, [image_id]
        )
        return "deleted during indexing"
    return "indexed"


async def sweep(ctx: dict[str, Any]) -> dict[str, int]:
    """Periodic repair: re-queue jobs whose worker died, drop uploads never completed."""
    requeued = gave_up = abandoned = 0
    async with SessionFactory() as session:
        stuck = await gallery_service.find_stuck(
            session, timedelta(minutes=indexing_settings.STUCK_AFTER_MINUTES)
        )
        for image in stuck:
            if image.attempts >= indexing_settings.MAX_TRIES:
                await gallery_service.mark_failed(
                    session, image.id, error="Worker lost the job too many times", will_retry=False
                )
                gave_up += 1
            elif await indexing_service.enqueue_index(ctx["redis"], image.id):
                requeued += 1

        for image in await gallery_service.find_abandoned(
            session, timedelta(hours=indexing_settings.ABANDONED_AFTER_HOURS)
        ):
            await ctx["storage"].delete(image.storage_key)  # in case it was uploaded anyway
            await gallery_service.delete_image(session, image.id)
            abandoned += 1
        await session.commit()

    result = {"requeued": requeued, "gave_up": gave_up, "abandoned": abandoned}
    if any(result.values()):
        logger.info("Sweep: %s", result)
    return result
