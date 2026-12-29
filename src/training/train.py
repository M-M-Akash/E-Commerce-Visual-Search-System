"""Fine-tune the encoder's last layer on the store's pairs and save the result in MLflow:

    docker compose --profile training up -d mlflow
    uv run python -m src.training.train

Changes nothing in the store or in search; see `src.encoders.deploy` for that. Always starts from
the published encoder, and compares the result with the live version.
"""

import asyncio
import resource
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.database import SessionFactory, engine
from src.encoders import service as encoder_service
from src.indexing.config import indexing_settings
from src.ml.backends import load_torch_encoder
from src.ml.config import ml_settings
from src.ml.encoder import LastLayer
from src.ml.exceptions import InvalidImage
from src.ml.service import VisualSearchModels, load_encoder_transform
from src.storage.config import storage_settings
from src.storage.service import ObjectNotFound, ObjectStorage, ObjectTooLarge
from src.training import finetune, service, tracking
from src.training.compare import Comparison, Label, compare
from src.training.config import training_settings
from src.training.exceptions import MlflowUnavailable, TooFewPairs

PROGRESS_EVERY = 50


@dataclass(frozen=True, slots=True)
class Outcome:
    layer: nn.Linear
    trained_on: list[service.CatalogueItem]
    losses: list[float]
    current: dict[str, service.Summary]
    new: dict[str, service.Summary]
    curve: dict[int, float]  # nDCG by percentage of the training pairs; empty with few pairs
    comparison: Comparison | None  # None if no pair can be measured
    lowest_right_score: float  # of an anchor with its own product, on pairs not trained on
    seen_by_current: int  # tested pairs that the current model was trained on


async def read_photos(
    catalogue: list[service.CatalogueItem],
) -> tuple[nn.Linear, finetune.Features]:
    """The published last layer, and every photo's Swin output. Skips unreadable photos."""
    Image.MAX_IMAGE_PIXELS = ml_settings.MAX_IMAGE_PIXELS
    if ml_settings.TORCH_NUM_THREADS:
        torch.set_num_threads(ml_settings.TORCH_NUM_THREADS)
    encoder = await asyncio.to_thread(load_torch_encoder, ml_settings)
    transform = await asyncio.to_thread(load_encoder_transform, ml_settings)

    def swin_output(data: bytes) -> np.ndarray:
        image = transform(VisualSearchModels.decode_image(data))
        with torch.inference_mode():
            return encoder.swin(image[None]).pooler_output[0].numpy()

    positives: dict[int, np.ndarray] = {}
    anchors: dict[int, np.ndarray] = {}
    photos = [(item.product_id, item.positive_key, positives, "positive") for item in catalogue]
    photos += [
        (item.product_id, item.anchor_key, anchors, "anchor")
        for item in catalogue
        if item.anchor_key
    ]
    async with ObjectStorage.connect(storage_settings) as storage:
        for done, (product_id, key, outputs, kind) in enumerate(photos, start=1):
            try:
                data = await storage.download(key, indexing_settings.MAX_IMAGE_BYTES)
                outputs[product_id] = await asyncio.to_thread(swin_output, data)
            except (InvalidImage, ObjectNotFound, ObjectTooLarge) as exc:
                print(f"Skipped the {kind} of product {product_id}: {type(exc).__name__}")
            if done % PROGRESS_EVERY == 0:
                print(f"Read {done} of {len(photos)} photos")
    return encoder.embedding_layer.requires_grad_(False), finetune.Features(positives, anchors)


def _summaries(results: list[service.PairResult]) -> dict[str, service.Summary]:
    return service.summarise_by_category(
        results, training_settings.NDCG_K, training_settings.FIXED_CATALOGUE_SIZE
    )


def run(
    start: nn.Linear,
    features: finetune.Features,
    catalogue: list[service.CatalogueItem],
    *,
    live: nn.Linear | None = None,
    live_trained_on: Collection[int] = (),
) -> Outcome:
    """Train from `start`, and compare on pairs that were not trained on with the live model
    (`start` itself if there is no other)."""
    settings = training_settings
    catalogue = [item for item in catalogue if item.product_id in features.positives]
    pairs = [item for item in catalogue if item.product_id in features.anchors]
    trial = len(pairs) < settings.MIN_PAIRS
    rounds = finetune.split(pairs, settings)

    current, new, right_scores = [], [], []
    for r in rounds:
        layer, losses = finetune.train_layer(start, features, r.train, settings)
        current += finetune.rank_with(live or start, features, catalogue, r.test)
        new += finetune.rank_with(layer, features, catalogue, r.test)
        right_scores += finetune.right_scores(layer, features, r.test)
    curve = {
        percent: _summaries(results)["all"].ndcg
        for percent, results in finetune.learning_curve(
            start, features, catalogue, rounds, settings
        ).items()
        if results
    }
    if curve:
        curve[100] = _summaries(new)["all"].ndcg

    trained_on = rounds[0].train
    if trial:  # the rounds were only for testing
        trained_on = pairs
        layer, losses = finetune.train_layer(start, features, pairs, settings)
    return Outcome(
        layer=layer,
        trained_on=trained_on,
        losses=losses,
        current=_summaries(current),
        new=_summaries(new),
        curve=curve,
        comparison=compare(current, new, settings, trial=trial) if new else None,
        lowest_right_score=min(right_scores),
        seen_by_current=sum(r.item.product_id in live_trained_on for r in new),
    )


def report(outcome: Outcome) -> str:
    lines = [f"Trained on {len(outcome.trained_on)} pairs."]
    if outcome.comparison is None:
        return "\n".join([*lines, "Nothing to compare: every product is alone in its category."])
    k = training_settings.NDCG_K
    lines += ["", f"nDCG@{k}, on pairs the new model was not trained on:"]
    lines += [f"{'':8}{'pairs':>7}{'current':>10}{'new':>8}"]
    lines += [
        f"{name:8}{new.pairs:>7}{outcome.current[name].ndcg:>10.3f}{new.ndcg:>8.3f}"
        for name, new in outcome.new.items()
    ]
    c = outcome.comparison
    lines += [
        "",
        f"Difference {c.difference:+.3f}, 95% range {c.low:+.3f} to {c.high:+.3f}.",
        f"Result: {c.label.upper()}",
    ]
    if c.worse_categories:
        lines.append(f"Clearly worse for: {', '.join(c.worse_categories)}")
    if outcome.curve:
        points = ", ".join(f"{percent}%: {ndcg:.3f}" for percent, ndcg in outcome.curve.items())
        lines.append(f"nDCG by share of the training pairs: {points}")
    if c.label == Label.TRIAL:
        lines.append(
            f"Below {training_settings.MIN_PAIRS} pairs this says little about other products."
        )
    if outcome.seen_by_current:
        lines.append(
            f"The current model was trained on {outcome.seen_by_current} of the tested pairs, so "
            "it looks better here than it is."
        )
    return "\n".join(lines)


def charts(outcome: Outcome) -> dict[str, Mapping[int, float]]:
    """Points by step, per chart."""
    values: dict[str, Mapping[int, float]] = {
        "loss": dict(enumerate(outcome.losses, start=1)),
        "lowest_right_score": {0: outcome.lowest_right_score},
        "peak_memory_mb": {0: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
    }
    if outcome.curve:
        values["learning_curve"] = outcome.curve
    for name, summary in outcome.current.items():
        values[f"ndcg_current/{name}"] = {0: summary.ndcg}
    for name, summary in outcome.new.items():
        values[f"ndcg_new/{name}"] = {0: summary.ndcg}
    return values


async def main() -> None:
    url = training_settings.MLFLOW_URL
    await asyncio.to_thread(tracking.check_running, url)
    try:
        async with SessionFactory() as session:
            version = await encoder_service.get_live(session)
            fine_tuned = await encoder_service.load_fine_tuned(session, version)
            catalogue = await service.load_catalogue(session, version)
    finally:
        await engine.dispose()
    # Before the slow part. Repeated later, as some photos may turn out unreadable.
    finetune.split([item for item in catalogue if item.anchor_key], training_settings)

    with tracking.training_run(url) as saved:
        start, features = await read_photos(catalogue)
        outcome = await asyncio.to_thread(
            run,
            start,
            features,
            catalogue,
            live=fine_tuned.to_torch() if fine_tuned else None,
            live_trained_on=version.trained_on,
        )
        saved.settings(
            {
                "encoder": ml_settings.ENCODER_CHECKPOINT,
                "encoder_revision": ml_settings.ENCODER_REVISION,
                "compared_with": f"version {version.id}",
                "learning_rate": training_settings.LEARNING_RATE,
                "passes": training_settings.PASSES,
                "temperature": training_settings.TEMPERATURE,
                "batch_size": training_settings.BATCH_SIZE,
                "pairs": len(outcome.trained_on),
            }
        )
        saved.charts(charts(outcome))
        saved.model(
            LastLayer.from_torch(outcome.layer), [item.product_id for item in outcome.trained_on]
        )
        saved.label(outcome.comparison.label if outcome.comparison else "trial")
    print(report(outcome))
    print(f"\nSaved as run '{saved.name}' in experiment 'encoder-training' at {url}")
    print("To put it live: uv run python -m src.encoders.deploy approve")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (MlflowUnavailable, TooFewPairs) as exc:
        sys.exit(str(exc))
