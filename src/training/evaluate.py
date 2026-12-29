"""Measure the live encoder version on the store's pairs and add the scores to the MLflow charts:

    docker compose --profile training up -d mlflow
    uv run python -m src.training.evaluate

Only reads the store. For each product with both photos it searches with the anchor and looks
at which position the product comes back.
"""

import asyncio

import numpy as np

from src.database import SessionFactory, engine
from src.encoders import service as encoder_service
from src.indexing.config import indexing_settings
from src.ml.config import ml_settings
from src.ml.encoder import LastLayer
from src.ml.exceptions import InvalidImage
from src.ml.service import VisualSearchModels
from src.storage.config import storage_settings
from src.storage.service import ObjectNotFound, ObjectStorage, ObjectTooLarge
from src.training import service, tracking
from src.training.config import training_settings

WORST_SHOWN = 10


async def embed_anchors(
    items: list[service.CatalogueItem], fine_tuned: LastLayer | None
) -> dict[int, np.ndarray]:
    """By product id. Uses the published last layer if there is no `fine_tuned` one. Leaves out
    anchors that can't be read, and says so."""
    if not items:
        return {}
    models = await asyncio.to_thread(VisualSearchModels, ml_settings, load_detector=False)
    layer = fine_tuned or models.last_layer
    embeddings = {}
    async with ObjectStorage.connect(storage_settings) as storage:
        for item in items:
            try:
                data = await storage.download(item.anchor_key, indexing_settings.MAX_IMAGE_BYTES)
                output, _, _ = await asyncio.to_thread(models.photo_output, data)
            except (InvalidImage, ObjectNotFound, ObjectTooLarge) as exc:
                print(f"Skipped product {item.product_id}: {type(exc).__name__} for its anchor")
                continue
            embeddings[item.product_id] = layer.embed(output)
    return embeddings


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


async def main() -> None:
    try:
        async with SessionFactory() as session:
            version = await encoder_service.get_live(session)
            fine_tuned = await encoder_service.load_fine_tuned(session, version)
            catalogue = await service.load_catalogue(session, version)
    finally:
        await engine.dispose()
    anchors = await embed_anchors(service.measurable(catalogue), fine_tuned)
    results = service.rank_pairs(catalogue, anchors)
    summaries = service.summarise_by_category(
        results, training_settings.NDCG_K, training_settings.FIXED_CATALOGUE_SIZE
    )
    print(f"Encoder version {version.id}, which is live.")
    print(report(catalogue, results, summaries))
    if not summaries:
        return
    url = training_settings.MLFLOW_URL
    if await asyncio.to_thread(tracking.record, url, summaries):
        print(f"\nAdded to the charts at {url}")
    else:
        print(
            f"\nNot recorded: MLflow at {url} did not answer. Start it with: "
            "docker compose --profile training up -d mlflow"
        )


if __name__ == "__main__":
    asyncio.run(main())
