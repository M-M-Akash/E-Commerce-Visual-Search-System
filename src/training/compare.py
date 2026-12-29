"""Is the new model better than the current one, or is the difference only chance?"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from src.training.config import TrainingConfig
from src.training.metrics import ndcg_at_position
from src.training.service import PairResult


class Label(StrEnum):
    TRIAL = "trial"  # too few pairs to judge
    BETTER = "better"
    NOT_BETTER = "not better"


@dataclass(frozen=True, slots=True)
class Comparison:
    label: Label
    difference: float  # in nDCG, above zero if the new model is better
    low: float  # the 95% range of the difference
    high: float
    worse_categories: list[str]


def compare(
    current: Sequence[PairResult],
    new: Sequence[PairResult],
    settings: TrainingConfig,
    *,
    trial: bool,
) -> Comparison:
    """Both models ranked the same pairs, at least one."""
    k = settings.NDCG_K
    before = {r.item.product_id: ndcg_at_position(r.position, k) for r in current}
    gains = np.array([ndcg_at_position(r.position, k) - before[r.item.product_id] for r in new])
    # How much the average moves if other, similar pairs had been tested (bootstrap).
    random = np.random.default_rng(0)
    averages = [random.choice(gains, len(gains)).mean() for _ in range(2000)]
    low, high = np.percentile(averages, [2.5, 97.5])

    worse = []
    categories = np.array([r.item.category.value for r in new])
    for category in sorted(set(categories)):
        gain = gains[categories == category]
        if len(gain) >= settings.MIN_CATEGORY_PAIRS and gain.mean() < -settings.MAX_CATEGORY_DROP:
            worse.append(category)

    label = Label.BETTER if low > 0 and not worse else Label.NOT_BETTER
    if trial:
        label = Label.TRIAL
    return Comparison(label, float(gains.mean()), float(low), float(high), worse)
