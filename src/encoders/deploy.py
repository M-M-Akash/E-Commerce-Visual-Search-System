"""Put a fine-tuned encoder live, or go back.

    uv run python -m src.encoders.deploy status
    uv run python -m src.encoders.deploy approve            # the newest training run
    uv run python -m src.encoders.deploy approve "<run name or id>" --min-score 0.25
    uv run python -m src.encoders.deploy rollback
    uv run python -m src.encoders.deploy cancel

After `approve`, the indexing worker embeds every product with the new version, and search
switches to it when none is missing. Only `approve` needs MLflow.
"""

import argparse
import asyncio
import sys

from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service as catalog_service
from src.catalog.constants import PhotoStatus
from src.catalog.models import PositiveImage
from src.database import SessionFactory, engine
from src.encoders import service
from src.encoders.constants import PUBLISHED_VERSION, VersionState
from src.encoders.exceptions import DeployError
from src.encoders.models import EncoderVersion
from src.indexing.config import indexing_settings
from src.indexing.service import create_queue, enqueue_prepare
from src.search.config import search_settings
from src.training.exceptions import MlflowUnavailable

MISSING_SHOWN = 10


def _describe(version: EncoderVersion) -> str:
    if version.id == PUBLISHED_VERSION:
        origin = "the published encoder"
    else:
        origin = f"{version.label}, trained on {len(version.trained_on)} pairs"
    score = search_settings.MIN_SCORE if version.min_score is None else version.min_score
    return f"version {version.id} ({origin}, minimum score {score:g})"


async def status(session: AsyncSession) -> str:
    products = await session.scalar(
        select(func.count())
        .select_from(PositiveImage)
        .where(PositiveImage.status == PhotoStatus.INDEXED)
    )
    lines = []
    for state in (VersionState.LIVE, VersionState.PREVIOUS, VersionState.PREPARING):
        version = await service.get_by_state(session, state)
        if version is None:
            continue
        lines.append(f"{state.capitalize():10} {_describe(version)}")
        missing = await catalog_service.count_without_vector(session, version)
        if state is VersionState.PREPARING:
            lines.append(f"{'':10} {products - missing} of {products} products embedded")
        elif missing:
            lines.append(f"{'':10} {missing} products can't be found with it")
        if version.error:
            photos = await catalog_service.list_without_vector(
                session, version, after_id=0, limit=MISSING_SHOWN
            )
            lines.append(f"{'':10} Problem: {version.error}")
            lines.append(
                f"{'':10} Missing products: {', '.join(str(p.product_id) for p in photos)}"
            )
            lines.append(f"{'':10} Tried again every few minutes. Or delete them, or `cancel`.")
    return "\n".join(lines)


async def _confirm(question: str) -> None:
    if (await asyncio.to_thread(input, f"{question} Type yes: ")).strip() != "yes":
        raise DeployError("Nothing was changed.")


async def approve(run: str | None, min_score: float | None) -> None:
    from src.training import tracking  # MLflow's client, which the servers don't have
    from src.training.config import training_settings

    url = training_settings.MLFLOW_URL
    trained = await asyncio.to_thread(tracking.load_training, url, run)
    limit = search_settings.MIN_SCORE if min_score is None else min_score
    print(f"Run {trained.name}: {trained.label}, trained on {len(trained.product_ids)} pairs.")
    for name, value in trained.scores.items():
        print(f"  {name}: {value:.3f}")
    if trained.lowest_right_score is not None and trained.lowest_right_score <= limit:
        print(
            f"Warning: a right product scored only {trained.lowest_right_score:.3f}. With the "
            f"minimum of {limit:g} it would not be shown. Consider a lower --min-score."
        )
    async with SessionFactory() as session:
        previous = await service.get_by_state(session, VersionState.PREVIOUS)
        await session.rollback()
        if previous:
            print(f"You can then no longer go back to {_describe(previous)}.")
        await _confirm("Embed all products with it and then put it live?")
        version = await service.prepare(
            session,
            trained.layer,
            mlflow_run_id=trained.run_id,
            label=trained.label,
            trained_on=trained.product_ids,
            min_score=min_score,
        )
        await session.commit()
    try:
        queue = await create_queue(indexing_settings)
        await enqueue_prepare(queue, version.id)
        await queue.aclose()
    except (RedisError, OSError):
        print("The job queue did not answer. The worker will start within a few minutes.")
    print(f"Version {version.id} is being prepared by the worker. See `status`.")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Put a fine-tuned encoder live, or go back.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="which version is live, and how far a new one is")
    approving = commands.add_parser("approve", help="put a training run live")
    approving.add_argument("run", nargs="?", help="its name or id in MLflow; default: the newest")
    approving.add_argument("--min-score", type=float, help="default: SEARCH_MIN_SCORE")
    commands.add_parser("rollback", help="swap the live and the previous version")
    commands.add_parser("cancel", help="stop preparing a version")
    args = parser.parse_args()

    try:
        if args.command == "approve":
            await approve(args.run, args.min_score)
            return
        async with SessionFactory() as session:
            if args.command == "rollback":
                live = await service.roll_back(session)
                await session.commit()
                print(f"Search now uses {_describe(live)}.")
            elif args.command == "cancel":
                version = await service.cancel(session)
                await session.commit()
                print(f"Cancelled version {version.id}. Search was not affected.")
            else:
                print(await status(session))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (DeployError, MlflowUnavailable) as exc:
        sys.exit(str(exc))
