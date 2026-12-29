"""Measures the encoder on the store's own pairs: does each anchor find its product?"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service as catalog_service
from src.catalog.constants import Category, PhotoStatus
from src.catalog.models import AnchorImage, PositiveImage, Product
from src.encoders.models import EncoderVersion
from src.training import metrics


@dataclass(frozen=True, slots=True)
class CatalogueItem:
    """A searchable product. `anchor_key` is None until its anchor is uploaded."""

    product_id: int
    name: str
    category: Category
    sha256: str  # of the positive
    embedding: np.ndarray
    positive_key: str
    anchor_key: str | None


@dataclass(frozen=True, slots=True)
class PairResult:
    item: CatalogueItem
    position: int
    products: int  # it was ranked among, itself included


@dataclass(frozen=True, slots=True)
class Summary:
    pairs: int
    ndcg: float
    ndcg_fixed_catalogue: float
    right_first: float
    random_ndcg: float


async def load_catalogue(session: AsyncSession, version: EncoderVersion) -> list[CatalogueItem]:
    """Every product that search can return with this encoder version, with its vectors."""
    vector, made_by = catalog_service.vector_columns(version)
    rows = await session.execute(
        select(
            Product.id,
            Product.name,
            PositiveImage.category,
            PositiveImage.sha256,
            vector,
            PositiveImage.storage_key,
            AnchorImage.storage_key,
        )
        .join(PositiveImage, PositiveImage.product_id == Product.id)
        .outerjoin(
            AnchorImage,
            and_(AnchorImage.product_id == Product.id, AnchorImage.size_bytes.is_not(None)),
        )
        .where(PositiveImage.status == PhotoStatus.INDEXED, made_by == version.id)
        .order_by(Product.id)
    )
    items = []
    for product_id, name, category, sha256, embedding, positive_key, anchor_key in rows:
        embedding = np.asarray(embedding, dtype=np.float32)
        items.append(
            CatalogueItem(product_id, name, category, sha256, embedding, positive_key, anchor_key)
        )
    return items


def _competitors(item: CatalogueItem, catalogue: Iterable[CatalogueItem]) -> list[CatalogueItem]:
    """The wrong answers for this item's anchor. Another shop's product with the same photo is
    the same item, so it is neither right nor wrong."""
    return [
        other
        for other in catalogue
        if other.category == item.category and other.sha256 != item.sha256
    ]


def measurable(catalogue: Sequence[CatalogueItem]) -> list[CatalogueItem]:
    """Items with an anchor and something to confuse it with. A product alone in its category
    always comes first, whatever the encoder does."""
    photos = defaultdict(set)
    for item in catalogue:
        photos[item.category].add(item.sha256)
    return [item for item in catalogue if item.anchor_key and len(photos[item.category]) > 1]


def rank_pairs(
    catalogue: Sequence[CatalogueItem], anchors: Mapping[int, np.ndarray]
) -> list[PairResult]:
    """`anchors`: the embedding of each anchor, by product id. Compares with every product of
    the category, without the index or the minimum score, so only the encoder is measured."""
    results = []
    for item in catalogue:
        if item.product_id not in anchors:
            continue
        anchor = anchors[item.product_id]
        wrong = _competitors(item, catalogue)
        scores = np.array([other.embedding @ anchor for other in wrong])
        position = metrics.position_of(item.embedding @ anchor, scores)
        results.append(PairResult(item, position, products=len(wrong) + 1))
    return results


def summarise(results: Sequence[PairResult], k: int, fixed_size: int) -> Summary:
    """Averages over at least one result."""

    def average(values: Iterable[float]) -> float:
        return float(np.mean(list(values)))

    return Summary(
        pairs=len(results),
        ndcg=average(metrics.ndcg_at_position(r.position, k) for r in results),
        ndcg_fixed_catalogue=average(
            metrics.ndcg_in_smaller_catalogue(r.position, r.products, fixed_size, k)
            for r in results
        ),
        right_first=average(r.position == 1 for r in results),
        random_ndcg=average(metrics.random_ndcg(r.products, k) for r in results),
    )


def summarise_by_category(
    results: Sequence[PairResult], k: int, fixed_size: int
) -> dict[str, Summary]:
    """The whole store as "all", then each measured category."""
    groups = {"all": list(results)} if results else {}
    for category in Category:
        if group := [r for r in results if r.item.category == category]:
            groups[category.value] = group
    return {name: summarise(group, k, fixed_size) for name, group in groups.items()}


def chart_values(summaries: Mapping[str, Summary]) -> dict[str, float]:
    """The few numbers worth a chart, by chart name. The command prints the rest."""
    store = summaries["all"]
    return {
        "ndcg_fixed_catalogue/all": store.ndcg_fixed_catalogue,
        "pairs/all": store.pairs,
        # Per category too: one getting worse can hide in the average.
        **{f"ndcg/{name}": summary.ndcg for name, summary in summaries.items()},
    }
