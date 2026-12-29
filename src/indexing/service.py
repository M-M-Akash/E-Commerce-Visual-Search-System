from arq import ArqRedis, create_pool
from arq.connections import RedisSettings

from src.indexing.config import IndexingConfig, indexing_settings
from src.indexing.constants import (
    CHECK_QUALITY_TASK,
    INDEX_POSITIVE_TASK,
    PREPARE_VERSION_TASK,
    index_job_id,
)


def redis_settings(settings: IndexingConfig) -> RedisSettings:
    return RedisSettings.from_dsn(str(settings.REDIS_URL))


async def create_queue(settings: IndexingConfig) -> ArqRedis:
    return await create_pool(redis_settings(settings), default_queue_name=settings.QUEUE_NAME)


async def enqueue_positive(queue: ArqRedis, photo_id: int) -> bool:
    """Queue a positive's job. Returns False if one is already queued for it."""
    # Queue name is explicit: the worker's own ctx["redis"] pool defaults to arq's queue.
    job = await queue.enqueue_job(
        INDEX_POSITIVE_TASK,
        photo_id,
        _job_id=index_job_id(photo_id),
        _queue_name=indexing_settings.QUEUE_NAME,
    )
    return job is not None


async def enqueue_prepare(queue: ArqRedis, version_id: int, after_id: int = 0) -> bool:
    """Queue the next batch of products (those after `after_id`) for a new encoder version."""
    job = await queue.enqueue_job(
        PREPARE_VERSION_TASK,
        version_id,
        after_id,
        _job_id=f"{PREPARE_VERSION_TASK}:{version_id}:{after_id}",
        _queue_name=indexing_settings.QUEUE_NAME,
    )
    return job is not None


async def enqueue_quality_check(queue: ArqRedis) -> bool:
    job = await queue.enqueue_job(
        CHECK_QUALITY_TASK, _job_id=CHECK_QUALITY_TASK, _queue_name=indexing_settings.QUEUE_NAME
    )
    return job is not None
