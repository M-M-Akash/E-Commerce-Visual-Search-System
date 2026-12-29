from pydantic import Field, RedisDsn
from pydantic_settings import BaseSettings, SettingsConfigDict


class IndexingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INDEXING_", env_file=".env", extra="ignore")

    REDIS_URL: RedisDsn = RedisDsn("redis://localhost:6379/0")
    QUEUE_NAME: str = "arq:indexing"

    # Each job is one CPU-bound forward pass; run more worker processes to scale,
    # not more concurrent jobs per process.
    MAX_CONCURRENT_JOBS: int = Field(default=1, ge=1)
    MAX_TRIES: int = Field(default=3, ge=1)
    RETRY_DELAY_SECONDS: int = Field(default=10, ge=0)
    JOB_TIMEOUT_SECONDS: int = Field(default=120, ge=1)

    # Largest object the worker will download and decode.
    MAX_IMAGE_BYTES: int = Field(default=20 * 1024 * 1024, ge=1)

    # Sweeper: a PROCESSING row untouched this long lost its worker and is re-queued;
    # a PENDING row this old was never uploaded and is deleted.
    STUCK_AFTER_MINUTES: int = Field(default=15, ge=1)
    ABANDONED_AFTER_HOURS: int = Field(default=24, ge=1)

    # Embedding every product with a new encoder version. Small batches: uploads that arrive in
    # between are handled before the next batch.
    PREPARE_BATCH_SIZE: int = Field(default=20, ge=1)
    # Start over if it made no progress for this long. Also retries photos that failed.
    PREPARE_RETRY_MINUTES: int = Field(default=5, ge=1)


indexing_settings = IndexingConfig()
