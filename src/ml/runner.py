"""A small dedicated thread pool for model inference.

Why not Starlette's default threadpool (`run_in_threadpool`)? It has 40 threads shared
with every sync route and dependency. Forty concurrent forward passes on a few cores
just thrash the CPU and raise every request's latency. A bounded pool queues extra
requests instead, and PyTorch releases the GIL inside its kernels, so the event loop
stays responsive while a forward pass runs.
"""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class InferenceRunner:
    def __init__(self, max_workers: int) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="inference")

    async def run[**P, R](self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, partial(fn, *args, **kwargs))

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)
