"""Indexing worker. Run one or more of these next to the API:

    uv run arq src.indexing.worker.WorkerSettings

It embeds positives and stores the vectors in Postgres, and does so again for a new encoder
version. Every night it measures the search quality. Anchors need no processing. Scale by running
more worker processes.
"""

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Any

from arq import cron, func

from src.database import engine
from src.indexing.config import indexing_settings
from src.indexing.constants import (
    CHECK_QUALITY_TASK,
    INDEX_POSITIVE_TASK,
    PREPARE_VERSION_TASK,
)
from src.indexing.service import redis_settings
from src.indexing.tasks import check_quality, index_positive, prepare_version, sweep
from src.ml.config import ml_settings
from src.ml.runner import InferenceRunner
from src.ml.service import VisualSearchModels
from src.storage.config import storage_settings
from src.storage.service import ObjectStorage

# The arq CLI configures the "arq" logger itself; only add a handler for our own code,
# not the root logger (that would print every arq line twice).
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
logging.getLogger("src").addHandler(_handler)
logging.getLogger("src").setLevel(logging.INFO)


async def startup(ctx: dict[str, Any]) -> None:
    stack = AsyncExitStack()
    ctx["exit_stack"] = stack
    # Whole product photos are embedded, so there is nothing to detect.
    ctx["models"] = await asyncio.to_thread(VisualSearchModels, ml_settings, load_detector=False)
    ctx["runner"] = InferenceRunner(max_workers=1)
    stack.callback(ctx["runner"].shutdown)
    ctx["storage"] = await stack.enter_async_context(ObjectStorage.connect(storage_settings))
    stack.push_async_callback(engine.dispose)


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["exit_stack"].aclose()


class WorkerSettings:
    functions = [
        func(
            index_positive,
            name=INDEX_POSITIVE_TASK,
            max_tries=indexing_settings.MAX_TRIES,
            timeout=indexing_settings.JOB_TIMEOUT_SECONDS,
        ),
        # Never retried by Arq: `sweep` starts them again.
        func(prepare_version, name=PREPARE_VERSION_TASK, max_tries=1, timeout=600),
        func(check_quality, name=CHECK_QUALITY_TASK, max_tries=1, timeout=600),
    ]
    cron_jobs = [cron(sweep, minute=set(range(0, 60, 5)), run_at_startup=True)]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = redis_settings(indexing_settings)
    queue_name = indexing_settings.QUEUE_NAME
    max_jobs = indexing_settings.MAX_CONCURRENT_JOBS
    # Job outcomes live in Postgres; storing results would also block re-enqueueing
    # the same job id (e.g. a retry after FAILED).
    keep_result = 0
