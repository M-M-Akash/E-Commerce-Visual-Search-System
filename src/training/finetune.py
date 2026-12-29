"""Trains the encoder's last layer. The Swin part is frozen: photos pass through it once, and
training then works on its outputs, which takes seconds on a CPU."""

import copy
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.training import service
from src.training.config import TrainingConfig
from src.training.exceptions import TooFewPairs

SEED = 0
CURVE_SHARES = (0.25, 0.5, 0.75)


@dataclass(frozen=True, slots=True)
class Features:
    """Swin outputs, by product id. Every item has a positive; an anchor only if it has one."""

    positives: Mapping[int, np.ndarray]
    anchors: Mapping[int, np.ndarray]


@dataclass(frozen=True, slots=True)
class Round:
    """A training that is tested on pairs it has not seen."""

    train: list[service.CatalogueItem]
    test: list[service.CatalogueItem]


def _tensor(features: Mapping[int, np.ndarray], items: Sequence[service.CatalogueItem]):
    return torch.from_numpy(np.stack([features[item.product_id] for item in items]))


def embed(layer: nn.Linear, features: Mapping[int, np.ndarray]) -> dict[int, np.ndarray]:
    """What the whole encoder would return with this last layer."""
    if not features:
        return {}
    with torch.inference_mode():
        vectors = F.normalize(layer(torch.from_numpy(np.stack(list(features.values())))), dim=1)
    return dict(zip(features, vectors.numpy(), strict=True))


def train_layer(
    start: nn.Linear,
    features: Features,
    pairs: Sequence[service.CatalogueItem],
    settings: TrainingConfig,
) -> tuple[nn.Linear, list[float]]:
    """A trained copy of `start`, and the loss of each pass. Contrastive: each anchor is pulled
    towards its own positive and pushed away from the others in the batch."""
    layer = copy.deepcopy(start).requires_grad_(True)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=settings.LEARNING_RATE, weight_decay=0)
    anchors, positives = _tensor(features.anchors, pairs), _tensor(features.positives, pairs)
    photo_ids = {sha256: i for i, sha256 in enumerate({pair.sha256 for pair in pairs})}
    photos = torch.tensor([photo_ids[pair.sha256] for pair in pairs])
    shuffle = torch.Generator().manual_seed(SEED)

    losses = []
    for _ in range(settings.PASSES):
        total = 0.0
        for batch in torch.randperm(len(pairs), generator=shuffle).split(settings.BATCH_SIZE):
            anchor = F.normalize(layer(anchors[batch]), dim=1)
            positive = F.normalize(layer(positives[batch]), dim=1)
            scores = anchor @ positive.T / settings.TEMPERATURE
            # The same photo in another shop is the same item, so don't push it away.
            same_photo = photos[batch][:, None] == photos[batch][None]
            same_photo.fill_diagonal_(False)
            scores = scores.masked_fill(same_photo, float("-inf"))
            loss = F.cross_entropy(scores, torch.arange(len(batch)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(pairs))
    return layer.requires_grad_(False), losses


def is_test_photo(sha256: str, share: float) -> bool:
    """Decided by the photo alone, so a pair never changes sides between trainings."""
    digest = hashlib.sha256(f"test-split:{sha256}".encode()).digest()
    return int.from_bytes(digest[:8]) / 2**64 < share


def split(pairs: Sequence[service.CatalogueItem], settings: TrainingConfig) -> list[Round]:
    """One round with a fixed test share; with few pairs, several that together test each pair.
    The same photo in two shops always stays on one side."""
    if len(pairs) >= settings.MIN_PAIRS:
        test = {p.sha256 for p in pairs if is_test_photo(p.sha256, settings.TEST_SHARE)}
        groups = [test]
    else:
        photos = sorted({pair.sha256 for pair in pairs})
        if len(photos) < 3:  # two to train on, one to test
            raise TooFewPairs(f"Training needs at least 3 different pairs, found {len(photos)}")
        count = min(settings.TRIAL_ROUNDS, len(photos))
        groups = [set(photos[i::count]) for i in range(count)]
    return [
        Round(
            train=[pair for pair in pairs if pair.sha256 not in group],
            test=[pair for pair in pairs if pair.sha256 in group],
        )
        for group in groups
    ]


def rank_with(
    layer: nn.Linear,
    features: Features,
    catalogue: Sequence[service.CatalogueItem],
    pairs: Sequence[service.CatalogueItem],
) -> list[service.PairResult]:
    """Ranks the pairs' anchors among all products, as if the store were embedded with `layer`."""
    positives = embed(layer, features.positives)
    items = [replace(item, embedding=positives[item.product_id]) for item in catalogue]
    wanted = {item.product_id for item in service.measurable(catalogue)}
    anchors = {
        pair.product_id: features.anchors[pair.product_id]
        for pair in pairs
        if pair.product_id in wanted
    }
    return service.rank_pairs(items, embed(layer, anchors))


def right_scores(
    layer: nn.Linear, features: Features, pairs: Sequence[service.CatalogueItem]
) -> list[float]:
    """The similarity of each pair's own two photos."""
    ids = [pair.product_id for pair in pairs]
    anchors = embed(layer, {i: features.anchors[i] for i in ids})
    positives = embed(layer, {i: features.positives[i] for i in ids})
    return [float(anchors[i] @ positives[i]) for i in ids]


def learning_curve(
    start: nn.Linear,
    features: Features,
    catalogue: Sequence[service.CatalogueItem],
    rounds: Sequence[Round],
    settings: TrainingConfig,
) -> dict[int, list[service.PairResult]]:
    """Results after training on only a part of the pairs, by percentage."""
    if min(len(r.train) for r in rounds) < settings.MIN_CURVE_PAIRS:
        return {}
    curve: dict[int, list[service.PairResult]] = {}
    for share in CURVE_SHARES:
        results = []
        for r in rounds:
            order = np.random.default_rng(SEED).permutation(len(r.train))
            part = [r.train[i] for i in order[: int(len(order) * share)]]
            layer, _ = train_layer(start, features, part, settings)
            results += rank_with(layer, features, catalogue, r.test)
        curve[round(share * 100)] = results
    return curve
