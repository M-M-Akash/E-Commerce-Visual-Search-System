from collections.abc import AsyncIterator

import numpy as np
from PIL import Image
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncSession

from src.gallery import service as gallery_service
from src.ml.runner import InferenceRunner
from src.ml.service import Detection, VisualSearchModels
from src.search.config import search_settings
from src.search.constants import OVERFETCH
from src.search.schemas import (
    BoundingBox,
    DetectedBox,
    DetectionsEvent,
    DoneEvent,
    Match,
    MatchesEvent,
)
from src.storage.service import ObjectStorage
from src.vector_store import service as vector_store_service


def _to_box(detection: Detection) -> DetectedBox:
    x1, y1, x2, y2 = detection.box
    return DetectedBox(
        category=detection.category,
        score=round(detection.score, 4),
        box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


async def _find_matches(
    embeddings: np.ndarray,
    detections: list[Detection],
    top_k: int,
    *,
    qdrant: AsyncQdrantClient,
    collection: str,
    session: AsyncSession,
    storage: ObjectStorage,
) -> list[list[Match]]:
    """Gallery matches for each embedding, best first."""
    # One batched Qdrant round trip. Fetch a few extra so hits that Postgres filters out
    # below don't shrink the result list.
    hits_per_item = await vector_store_service.search_by_category(
        qdrant, collection, embeddings, [d.category for d in detections], top_k + OVERFETCH
    )

    # Postgres is the source of truth: only rows that are INDEXED right now are shown.
    # One query for all hits.
    rows = await gallery_service.get_indexed_by_ids(
        session, (hit.image_id for hits in hits_per_item for hit in hits)
    )

    return [
        [
            Match(
                image_id=hit.image_id,
                score=round(hit.score, 4),
                category=row.category,
                image_url=await storage.public_url(row.storage_key),
                width=row.width,
                height=row.height,
            )
            for hit in hits
            if hit.score > search_settings.MIN_SCORE and (row := rows.get(hit.image_id)) is not None
        ][:top_k]
        for hits in hits_per_item
    ]


async def stream_matches(
    image: Image.Image,
    detections: list[Detection],
    top_k: int,
    *,
    models: VisualSearchModels,
    runner: InferenceRunner,
    qdrant: AsyncQdrantClient,
    collection: str,
    session: AsyncSession,
    storage: ObjectStorage,
) -> AsyncIterator[str]:
    """Events as JSON lines. Items are embedded one at a time so the first products show
    early; on a CPU a batch takes about as long as its items one by one. Other searches get
    their turn on the inference pool in between, and a client that leaves stops the work."""

    def line(event: DetectionsEvent | MatchesEvent | DoneEvent) -> str:
        return event.model_dump_json() + "\n"

    yield line(
        DetectionsEvent(
            image_width=image.width,
            image_height=image.height,
            items=[_to_box(d) for d in detections],
        )
    )
    for index, detection in enumerate(detections):
        embeddings = await runner.run(models.embed_items, image, [detection])
        [matches] = await _find_matches(
            embeddings,
            [detection],
            top_k,
            qdrant=qdrant,
            collection=collection,
            session=session,
            storage=storage,
        )
        # Give the connection back to the pool while the next item waits for the CPU.
        await session.rollback()
        yield line(MatchesEvent(index=index, matches=matches))
    yield line(DoneEvent())
