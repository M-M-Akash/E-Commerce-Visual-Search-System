from qdrant_client import AsyncQdrantClient, models

from src.ml.constants import EMBEDDING_DIM
from src.vector_store.config import QdrantConfig
from src.vector_store.constants import PayloadKey


def create_client(settings: QdrantConfig) -> AsyncQdrantClient:
    return AsyncQdrantClient(
        url=settings.URL,
        api_key=settings.API_KEY.get_secret_value() if settings.API_KEY else None,
        prefer_grpc=settings.PREFER_GRPC,
        timeout=settings.TIMEOUT_SECONDS,
    )


async def ensure_collection(client: AsyncQdrantClient, collection: str) -> bool:
    """Create the collection and its payload indexes if missing. Returns True if created.

    Idempotent, so it's safe to run on every startup.
    """
    created = False
    if not await client.collection_exists(collection):
        await client.create_collection(
            collection,
            vectors_config=models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE),
        )
        created = True
    # Without a payload index, filtered search scans payloads instead of using the
    # filter-aware HNSW graph. `is_tenant` co-locates points of a category on disk.
    await client.create_payload_index(
        collection,
        field_name=PayloadKey.CATEGORY,
        field_schema=models.KeywordIndexParams(
            type=models.KeywordIndexType.KEYWORD, is_tenant=True
        ),
        wait=True,
    )
    return created
