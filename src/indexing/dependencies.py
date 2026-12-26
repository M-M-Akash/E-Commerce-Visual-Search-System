from typing import Annotated

from arq import ArqRedis
from fastapi import Depends, Request


async def get_queue(request: Request) -> ArqRedis:
    return request.app.state.queue


QueueDep = Annotated[ArqRedis, Depends(get_queue)]
