from uuid import UUID

from arq import ArqRedis, create_pool
from arq.connections import RedisSettings

from src.indexing.config import IndexingConfig, indexing_settings
from src.indexing.constants import INDEX_IMAGE_TASK, index_job_id


def redis_settings(settings: IndexingConfig) -> RedisSettings:
    return RedisSettings.from_dsn(str(settings.REDIS_URL))


async def create_queue(settings: IndexingConfig) -> ArqRedis:
    return await create_pool(redis_settings(settings), default_queue_name=settings.QUEUE_NAME)


async def enqueue_index(queue: ArqRedis, image_id: UUID) -> bool:
    """Queue an indexing job. Returns False if one is already queued for this image."""
    # Queue name is explicit: the worker's own ctx["redis"] pool defaults to arq's queue.
    job = await queue.enqueue_job(
        INDEX_IMAGE_TASK,
        str(image_id),
        _job_id=index_job_id(image_id),
        _queue_name=indexing_settings.QUEUE_NAME,
    )
    return job is not None
