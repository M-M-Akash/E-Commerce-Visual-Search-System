"""Measure the live encoder version on the store's pairs and add the scores to the MLflow charts:

    docker compose --profile training up -d mlflow
    uv run python -m src.training.evaluate

Only reads the store. For each product with both photos it searches with the anchor and looks
at which position the product comes back.
"""

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession

from src.alerts import service as alerts_service
from src.database import SessionFactory, engine
from src.encoders import service as encoder_service
from src.ml.config import ml_settings
from src.ml.service import VisualSearchModels
from src.storage.config import storage_settings
from src.storage.service import ObjectStorage
from src.training import service, tracking
from src.training.config import training_settings
from src.training.measure import embed_anchors

WORST_SHOWN = 10


def report(
    catalogue: list[service.CatalogueItem],
    results: list[service.PairResult],
    summaries: dict[str, service.Summary],
) -> str:
    pairs = sum(item.anchor_key is not None for item in catalogue)
    alone = pairs - len(service.measurable(catalogue))
    lines = [f"{len(catalogue)} searchable products, {pairs} with an anchor."]
    if alone:
        lines.append(f"Left out {alone}: the only product in their category, so always first.")
    if not results:
        lines.append("Nothing to measure yet. Add more products to the same category.")
        return "\n".join(lines)

    k, size = training_settings.NDCG_K, training_settings.FIXED_CATALOGUE_SIZE
    lines += ["", f"{'':8}{'pairs':>7}{f'nDCG@{k}':>10}{f'of {size}':>9}{'random':>9}{'first':>8}"]
    lines += [
        f"{name:8}{s.pairs:>7}{s.ndcg:>10.3f}{s.ndcg_fixed_catalogue:>9.3f}"
        f"{s.random_ndcg:>9.3f}{s.right_first:>8.0%}"
        for name, s in summaries.items()
    ]
    lines += [
        "",
        f"of {size}: the same score as if a category had at most {size} products.",
        "random: what guessing would score. first: how often the right product came first.",
    ]
    worst = sorted((r for r in results if r.position > 1), key=lambda r: -r.position)
    if worst:
        lines += ["", "Worst pairs. Check that both photos show the same item:"]
        lines += [
            f"  product {r.item.product_id} ({r.item.category}, {r.item.name}): "
            f"position {r.position} of {r.products}"
            for r in worst[:WORST_SHOWN]
        ]
    if len(results) < training_settings.MIN_RELIABLE_PAIRS:
        lines += [
            "",
            f"Not reliable yet: {len(results)} measured pairs, "
            f"at least {training_settings.MIN_RELIABLE_PAIRS} are needed.",
        ]
    return "\n".join(lines)


async def add_to_charts(session: AsyncSession, url: str, charts: Mapping[str, float]) -> None:
    """This measurement, after those of the nightly checks that aren't there yet."""
    nights = await alerts_service.not_in_mlflow(session)
    points = [(night.created_at, night.charts) for night in nights]
    if charts:
        points.append((datetime.now(UTC), charts))
    if not points:
        return
    added = await asyncio.to_thread(tracking.record, url, points)
    await alerts_service.mark_in_mlflow(session, nights[:added])
    await session.commit()
    if added == len(points):
        print(f"\nAdded to the charts at {url}")
        if nights:
            print(f"Nightly checks also added: {len(nights)}")
    else:
        print(
            f"\nNot recorded: MLflow at {url} did not answer. Start it with: "
            "docker compose --profile training up -d mlflow"
        )


async def main() -> None:
    try:
        async with SessionFactory() as session:
            version = await encoder_service.get_live(session)
            fine_tuned = await encoder_service.load_fine_tuned(session, version)
            catalogue = await service.load_catalogue(session, version)
        anchors = {}
        if items := service.measurable(catalogue):
            models = await asyncio.to_thread(VisualSearchModels, ml_settings, load_detector=False)
            layer = fine_tuned or models.last_layer
            async with ObjectStorage.connect(storage_settings) as storage:
                anchors = await embed_anchors(items, models, layer, storage, asyncio.to_thread)
        results = service.rank_pairs(catalogue, anchors)
        summaries = service.summarise_by_category(
            results, training_settings.NDCG_K, training_settings.FIXED_CATALOGUE_SIZE
        )
        print(f"Encoder version {version.id}, which is live.")
        print(report(catalogue, results, summaries))
        async with SessionFactory() as session:
            charts = service.chart_values(summaries) if summaries else {}
            await add_to_charts(session, training_settings.MLFLOW_URL, charts)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
