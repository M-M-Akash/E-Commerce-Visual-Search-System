"""How good a ranking is. Every anchor has one right product, so a ranking is described by the
position of that product (1 = first)."""

from collections.abc import Sequence
from math import comb, log2

import numpy as np


def dcg(relevances: Sequence[float]) -> float:
    return sum(relevance / log2(i + 1) for i, relevance in enumerate(relevances, start=1))


def ndcg(relevances: Sequence[float], k: int) -> float:
    """DCG of a ranking divided by the DCG of the ideal order. `relevances` holds one score per
    result, best-ranked first; any scale works (0 or 1, or 0 to 5)."""
    ideal = dcg(sorted(relevances, reverse=True)[:k])
    return dcg(relevances[:k]) / ideal if ideal else 0.0


def ndcg_at_position(position: int, k: int) -> float:
    """`ndcg` when only the product at `position` is relevant."""
    return 1 / log2(position + 1) if position <= k else 0.0


def position_of(right: float, wrong: np.ndarray) -> int:
    """Position of the right product, given its score and those of the wrong ones. It loses
    ties: an encoder that gives every photo the same vector must not look perfect."""
    return 1 + int(np.count_nonzero(wrong >= right))


def ndcg_in_smaller_catalogue(position: int, products: int, size: int, k: int) -> float:
    """The average nDCG if only `size` of the `products` existed, the right one included.
    Exact, over every possible choice of the others, so the result has no randomness."""
    if products <= size:
        return ndcg_at_position(position, k)
    better, others, chosen = position - 1, products - 1, size - 1
    return sum(
        comb(better, n) * comb(others - better, chosen - n) / comb(others, chosen) / log2(n + 2)
        for n in range(min(better, chosen, k - 1) + 1)
    )


def random_ndcg(products: int, k: int) -> float:
    """The average nDCG of a random order."""
    return sum(ndcg_at_position(p, k) for p in range(1, min(products, k) + 1)) / products
