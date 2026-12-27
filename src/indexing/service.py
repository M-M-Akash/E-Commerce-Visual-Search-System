from uuid import UUID

from arq import ArqRedis, create_pool
from arq.connections import RedisSettings

from src.catalog.constants import PhotoKind
from src.indexing.config import IndexingConfig, indexing_settings
from src.indexing.constants import PHOTO_TASKS, photo_job_id


def redis_settings(settings: IndexingConfig) -> RedisSettings:
    return RedisSettings.from_dsn(str(settings.REDIS_URL))


async def create_queue(settings: IndexingConfig) -> ArqRedis:
    return await create_pool(redis_settings(settings), default_queue_name=settings.QUEUE_NAME)


async def enqueue_photo(queue: ArqRedis, kind: PhotoKind, photo_id: UUID) -> bool:
    """Queue a photo's job. Returns False if one is already queued for it."""
    # Queue name is explicit: the worker's own ctx["redis"] pool defaults to arq's queue.
    job = await queue.enqueue_job(
        PHOTO_TASKS[kind],
        str(photo_id),
        _job_id=photo_job_id(kind, photo_id),
        _queue_name=indexing_settings.QUEUE_NAME,
    )
    return job is not None
