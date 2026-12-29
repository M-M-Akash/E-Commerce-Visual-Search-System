from fastapi import APIRouter, status
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from src.database import DbSession
from src.exceptions import ErrorResponse, ServiceUnavailable
from src.indexing.dependencies import QueueDep

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", summary="Process is up")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get(
    "/ready",
    summary="Models loaded; Postgres and Redis reachable",
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}},
)
async def ready(session: DbSession, queue: QueueDep) -> dict[str, str]:
    # Models are loaded in the lifespan before the app accepts traffic, so reaching
    # this handler already implies they are ready.
    try:
        await session.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError) as exc:
        raise ServiceUnavailable("Postgres is unreachable") from exc
    try:
        await queue.ping()
    except (RedisError, OSError) as exc:
        raise ServiceUnavailable("Redis is unreachable") from exc
    return {"status": "ok"}
