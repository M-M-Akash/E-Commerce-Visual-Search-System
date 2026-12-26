from dataclasses import dataclass
from uuid import UUID

import numpy as np
from qdrant_client import AsyncQdrantClient, models

from src.vector_store.constants import PayloadKey


@dataclass(frozen=True, slots=True)
class VectorHit:
    image_id: UUID
    score: float
    category: str
    storage_key: str


def _category_filter(category: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key=PayloadKey.CATEGORY, match=models.MatchValue(value=category))
        ]
    )


async def search_by_category(
    client: AsyncQdrantClient,
    collection: str,
    embeddings: np.ndarray,
    categories: list[str],
    top_k: int,
) -> list[list[VectorHit]]:
    """Nearest neighbours for each embedding, restricted to its own category.

    All queries go to Qdrant in one batched round trip.
    """
    if len(embeddings) != len(categories):
        raise ValueError("embeddings and categories must have the same length")
    if len(embeddings) == 0:
        return []

    requests = [
        models.QueryRequest(
            query=embedding.tolist(),
            filter=_category_filter(category),
            limit=top_k,
            with_payload=[PayloadKey.CATEGORY, PayloadKey.STORAGE_KEY],
        )
        for embedding, category in zip(embeddings, categories, strict=True)
    ]
    responses = await client.query_batch_points(collection, requests=requests)

    return [
        [
            VectorHit(
                image_id=UUID(str(point.id)),
                score=point.score,
                category=point.payload[PayloadKey.CATEGORY],
                storage_key=point.payload[PayloadKey.STORAGE_KEY],
            )
            for point in response.points
        ]
        for response in responses
    ]


async def upsert_image(
    client: AsyncQdrantClient,
    collection: str,
    *,
    image_id: UUID,
    vector: np.ndarray,
    category: str,
    storage_key: str,
) -> None:
    """Idempotent: re-indexing the same image overwrites its point."""
    await client.upsert(
        collection,
        points=[
            models.PointStruct(
                id=str(image_id),
                vector=vector.tolist(),
                payload={PayloadKey.CATEGORY: category, PayloadKey.STORAGE_KEY: storage_key},
            )
        ],
        wait=True,
    )


async def delete_images(client: AsyncQdrantClient, collection: str, image_ids: list[UUID]) -> None:
    if image_ids:
        await client.delete(
            collection,
            points_selector=models.PointIdsList(points=[str(i) for i in image_ids]),
            wait=True,
        )
