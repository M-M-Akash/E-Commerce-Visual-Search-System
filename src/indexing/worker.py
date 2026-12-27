"""Indexing worker. Run one or more of these next to the API:

    uv run arq src.indexing.worker.WorkerSettings

It embeds positives and writes them to Qdrant, and finds the product in anchors. Scale by
running more worker processes.
"""

import asyncio
import logging
from contextlib import AsyncExitStack
from typing import Any

from arq import cron, func

from src.catalog.constants import PhotoKind
from src.database import engine
from src.indexing.config import indexing_settings
from src.indexing.constants import PHOTO_TASKS
from src.indexing.service import redis_settings
from src.indexing.tasks import index_positive, process_anchor, sweep
from src.ml.config import ml_settings
from src.ml.runner import InferenceRunner
from src.ml.service import VisualSearchModels
from src.storage.config import storage_settings
from src.storage.service import ObjectStorage
from src.vector_store.client import create_client, ensure_collection
from src.vector_store.config import qdrant_settings

# The arq CLI configures the "arq" logger itself; only add a handler for our own code,
# not the root logger (that would print every arq line twice).
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
logging.getLogger("src").addHandler(_handler)
logging.getLogger("src").setLevel(logging.INFO)


async def startup(ctx: dict[str, Any]) -> None:
    stack = AsyncExitStack()
    ctx["exit_stack"] = stack
    ctx["models"] = await asyncio.to_thread(VisualSearchModels, ml_settings)
    ctx["runner"] = InferenceRunner(max_workers=1)
    stack.callback(ctx["runner"].shutdown)
    ctx["qdrant"] = create_client(qdrant_settings)
    stack.push_async_callback(ctx["qdrant"].close)
    await ensure_collection(ctx["qdrant"], qdrant_settings.COLLECTION)
    ctx["storage"] = await stack.enter_async_context(ObjectStorage.connect(storage_settings))
    stack.push_async_callback(engine.dispose)


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["exit_stack"].aclose()


class WorkerSettings:
    functions = [
        func(
            task,
            name=PHOTO_TASKS[kind],
            max_tries=indexing_settings.MAX_TRIES,
            timeout=indexing_settings.JOB_TIMEOUT_SECONDS,
        )
        for kind, task in (
            (PhotoKind.POSITIVES, index_positive),
            (PhotoKind.ANCHORS, process_anchor),
        )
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
