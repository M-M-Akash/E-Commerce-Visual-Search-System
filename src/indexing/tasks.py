"""Arq jobs. They run in the worker process (`arq src.indexing.worker.WorkerSettings`),
never in the API process.

ctx keys (set by the worker's on_startup): models, runner, storage, redis.
"""

import hashlib
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
from arq import Retry
from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy import func

from src.alerts import service as alerts_service
from src.alerts.config import alerts_settings
from src.catalog import service as catalog_service
from src.catalog.constants import PhotoKind, PhotoStatus
from src.catalog.models import PositiveImage
from src.database import SessionFactory
from src.encoders import service as encoder_service
from src.encoders.constants import VersionState
from src.indexing import service as indexing_service
from src.indexing.config import indexing_settings
from src.ml.exceptions import InvalidImage
from src.storage.service import ObjectNotFound, ObjectTooLarge
from src.training import measure
from src.training import service as training_service
from src.training.config import training_settings

logger = logging.getLogger(__name__)

# Below the job's timeout, so a slow check still saves what it measured.
QUALITY_CHECK_SECONDS = 480


class HashMismatch(Exception):
    pass


# Worth retrying: storage hiccups, network errors, timeouts.
TRANSIENT_ERRORS = (
    BotoCoreError,
    ClientError,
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


async def _read(ctx: dict[str, Any], photo: PositiveImage) -> tuple[np.ndarray, int, int]:
    """Download, check and pass through Swin: (output, width, height)."""
    data = await ctx["storage"].download(photo.storage_key, indexing_settings.MAX_IMAGE_BYTES)
    # The client sent the hash, so duplicates could be hidden behind a wrong one.
    if hashlib.sha256(data).hexdigest() != photo.sha256:
        raise HashMismatch()
    return await ctx["runner"].run(ctx["models"].photo_output, data)


async def index_positive(ctx: dict[str, Any], photo_id: int) -> str:
    job_try: int = ctx.get("job_try", 1)

    async with SessionFactory() as session:
        photo = await catalog_service.claim(session, photo_id)
        await session.commit()
    if photo is None:
        logger.info("Positive %s gone or already finished; skipping", photo_id)
        return "skipped"

    try:
        output, width, height = await _read(ctx, photo)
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
        # Locked until the commit, so no switch can happen to a version that misses this photo.
        versions = await encoder_service.lock_in_use(session)
        published = ctx["models"].last_layer
        vectors = {
            version: (await encoder_service.load_layer(session, version, published)).embed(output)
            for version in versions.values()
        }
        # The vectors and INDEXED together, so search never sees one without the other.
        updated = await catalog_service.update_processing(
            session,
            photo_id,
            status=PhotoStatus.INDEXED,
            width=width,
            height=height,
            error=None,
            indexed_at=func.now(),
            **catalog_service.vector_values(vectors),
        )
        await session.commit()
    if not updated:
        return "deleted while processing"
    return str(PhotoStatus.INDEXED)


async def prepare_version(ctx: dict[str, Any], version_id: int, after_id: int) -> str:
    """Embed the next products with a new encoder version, then queue the batch after them.
    When none is left, search switches to it. Photos that fail are left for the next start."""
    async with SessionFactory() as session:
        version = await encoder_service.get_by_state(session, VersionState.PREPARING)
        if version is None or version.id != version_id:
            return "cancelled or already live"
        layer = await encoder_service.load_layer(session, version, ctx["models"].last_layer)
        photos = await catalog_service.list_without_vector(
            session, version, after_id=after_id, limit=indexing_settings.PREPARE_BATCH_SIZE
        )
    error = version.error if after_id else None
    for photo in photos:
        try:
            output, _, _ = await _read(ctx, photo)
        except (*PERMANENT_ERRORS, *TRANSIENT_ERRORS) as exc:
            reason = PERMANENT_ERRORS.get(type(exc), f"{type(exc).__name__}: {exc}")
            error = f"Product {photo.product_id}: {reason}"
            logger.warning("Version %s, %s", version_id, error)
            continue
        async with SessionFactory() as session:
            # If it was cancelled, its column may be another version's by now.
            in_use = await encoder_service.lock_in_use(session)
            if version_id not in {v.id for v in in_use.values()}:
                return "cancelled"
            await catalog_service.store_vector(session, photo.id, version, layer.embed(output))
            await session.commit()

    async with SessionFactory() as session:
        await encoder_service.note_progress(session, version_id, error)
        await session.commit()
        if photos:
            await indexing_service.enqueue_prepare(ctx["redis"], version_id, photos[-1].id)
            return f"embedded up to photo {photos[-1].id}"
        switched = await encoder_service.switch_to_prepared(session, version_id)
        await session.commit()
    if switched:
        logger.info("Encoder version %s is live", version_id)
        return "live"
    return "some products are still missing"


async def check_quality(ctx: dict[str, Any]) -> str:
    """The nightly check. If it fails, the next `sweep` starts it again."""
    check_date = alerts_service.current_check_date(alerts_settings)
    async with SessionFactory() as session:
        if await alerts_service.is_checked(session, check_date):
            return "already checked"
        version = await encoder_service.get_live(session)
        layer = await encoder_service.load_layer(session, version, ctx["models"].last_layer)
        catalogue = await training_service.load_catalogue(session, version)

    trained_on = set(version.trained_on)
    anchors = await measure.embed_anchors(
        measure.choose(catalogue, trained_on, alerts_settings.MAX_MEASURED_PAIRS),
        ctx["models"],
        layer,
        ctx["storage"],
        ctx["runner"].run,
        max_seconds=QUALITY_CHECK_SECONDS,
    )
    results = training_service.rank_pairs(catalogue, anchors)
    quality = measure.assess(catalogue, results, trained_on, training_settings)

    async with SessionFactory() as session:
        alerts = await alerts_service.save_check(
            session, check_date, version, quality, alerts_settings
        )
        await session.commit()
        if alerts is None:
            return "already checked"
        for alert in alerts:
            logger.warning("Alert: %s", alert.message)
        await alerts_service.send_waiting(session, alerts_settings)
    score = "no score yet" if quality.score is None else f"score {quality.score:.3f}"
    return f"{score} on {quality.scored_pairs} pairs, {len(alerts)} alerts"


async def _start_quality_check(ctx: dict[str, Any]) -> None:
    check_date = alerts_service.current_check_date(alerts_settings)
    async with SessionFactory() as session:
        checked = await alerts_service.is_checked(session, check_date)
        await alerts_service.send_waiting(session, alerts_settings)
    if not checked:
        await indexing_service.enqueue_quality_check(ctx["redis"])


async def _restart_stopped_prepare(ctx: dict[str, Any]) -> bool:
    async with SessionFactory() as session:
        version = await encoder_service.get_by_state(session, VersionState.PREPARING)
    retry_after = timedelta(minutes=indexing_settings.PREPARE_RETRY_MINUTES)
    if version is None or version.updated_at > datetime.now(UTC) - retry_after:
        return False
    return await indexing_service.enqueue_prepare(ctx["redis"], version.id)


async def sweep(ctx: dict[str, Any]) -> dict[str, int]:
    """Periodic repair: queue positives whose job was lost, drop uploads never completed.
    Also starts the nightly check, late if the worker was off, and sends waiting alerts."""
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
    if await _restart_stopped_prepare(ctx):
        logger.info("Sweep: continuing with the new encoder version")
    await _start_quality_check(ctx)
    if any(result.values()):
        logger.info("Sweep: %s", result)
    return result
