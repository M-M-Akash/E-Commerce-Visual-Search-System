"""Measuring a store, for the `evaluate` command and the nightly check."""

import hashlib
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np

from src.indexing.config import indexing_settings
from src.ml.encoder import LastLayer
from src.ml.exceptions import InvalidImage
from src.ml.service import VisualSearchModels
from src.storage.service import ObjectNotFound, ObjectStorage, ObjectTooLarge
from src.training import service
from src.training.config import TrainingConfig

logger = logging.getLogger(__name__)

WORST_SAVED = 3


@dataclass(frozen=True, slots=True)
class Quality:
    """What the nightly check saves. The score is nDCG in a catalogue of fixed size, only on
    pairs the encoder was not trained on: on the others it looks better than it is."""

    pairs: int  # in the whole store
    scored_pairs: int
    score: float | None
    worst_products: list[int]
    charts: dict[str, float]


async def embed_anchors(
    items: Sequence[service.CatalogueItem],
    models: VisualSearchModels,
    layer: LastLayer,
    storage: ObjectStorage,
    run: Callable[..., Awaitable],
    max_seconds: float = float("inf"),
) -> dict[int, np.ndarray]:
    """By product id. Leaves out anchors that can't be read, and those after `max_seconds`.
    `run` calls a blocking function in a thread."""
    stop_at = time.monotonic() + max_seconds
    embeddings = {}
    for item in items:
        if time.monotonic() > stop_at:
            logger.warning("Out of time: measured %d of %d pairs", len(embeddings), len(items))
            break
        try:
            data = await storage.download(item.anchor_key, indexing_settings.MAX_IMAGE_BYTES)
            output, _, _ = await run(models.photo_output, data)
        except (InvalidImage, ObjectNotFound, ObjectTooLarge) as exc:
            logger.warning(
                "Skipped product %s: %s for its anchor", item.product_id, type(exc).__name__
            )
            continue
        embeddings[item.product_id] = layer.embed(output)
    return embeddings


def choose(
    catalogue: Sequence[service.CatalogueItem], trained_on: Collection[int], limit: int
) -> list[service.CatalogueItem]:
    """The pairs to measure: first those the encoder was not trained on. The order within each
    group is fixed by the product id, so every night measures the same ones."""

    def order(item: service.CatalogueItem) -> tuple[bool, bytes]:
        return item.product_id in trained_on, hashlib.sha256(str(item.product_id).encode()).digest()

    return sorted(service.measurable(catalogue), key=order)[:limit]


def assess(
    catalogue: Sequence[service.CatalogueItem],
    results: Sequence[service.PairResult],
    trained_on: Collection[int],
    settings: TrainingConfig,
) -> Quality:
    k, size = settings.NDCG_K, settings.FIXED_CATALOGUE_SIZE
    unseen = [r for r in results if r.item.product_id not in trained_on]
    worst = sorted((r for r in unseen if r.position > 1), key=lambda r: -r.position)
    summaries = service.summarise_by_category(results, k, size)
    return Quality(
        pairs=sum(item.anchor_key is not None for item in catalogue),
        scored_pairs=len(unseen),
        score=service.summarise(unseen, k, size).ndcg_fixed_catalogue if unseen else None,
        worst_products=[r.item.product_id for r in worst[:WORST_SAVED]],
        charts=service.chart_values(summaries) if summaries else {},
    )
