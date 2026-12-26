from typing import Annotated

from fastapi import APIRouter, Query, status
from fastapi.responses import StreamingResponse

from src.database import DbSession
from src.exceptions import ErrorResponse
from src.ml.dependencies import InferenceRunnerDep, ModelsDep
from src.search import service
from src.search.constants import DEFAULT_TOP_K, MAX_TOP_K
from src.search.dependencies import QueryImageDep
from src.search.schemas import CategoriesResponse, SearchEvent
from src.storage.dependencies import StorageDep
from src.vector_store.config import qdrant_settings
from src.vector_store.dependencies import QdrantDep

router = APIRouter(prefix="/search", tags=["search"])

UPLOAD_ERRORS: dict = {
    status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse, "description": "Too large"},
    status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {
        "model": ErrorResponse,
        "description": "Not a JPEG, PNG or WebP upload",
    },
    status.HTTP_422_UNPROCESSABLE_CONTENT: {
        "model": ErrorResponse,
        "description": "File is not a decodable image",
    },
}


class NDJSONResponse(StreamingResponse):
    media_type = "application/x-ndjson"


@router.post(
    "/stream",
    summary="Search the gallery with a photo",
    description=(
        "Detects fashion items in the photo and returns the most similar gallery images within "
        "each item's category. One JSON object per line, sent as ready: first `detections` "
        "(all boxes), then one `matches` per item, then `done`. A stream that ends without "
        "`done` failed partway."
    ),
    response_class=NDJSONResponse,
    responses={status.HTTP_200_OK: {"model": SearchEvent}, **UPLOAD_ERRORS},
)
async def search_stream(
    image: QueryImageDep,
    models: ModelsDep,
    runner: InferenceRunnerDep,
    qdrant: QdrantDep,
    session: DbSession,
    storage: StorageDep,
    top_k: Annotated[int, Query(ge=1, le=MAX_TOP_K)] = DEFAULT_TOP_K,
) -> NDJSONResponse:
    # Before the response starts, so an unreadable photo is still a normal 422.
    photo, detections = await runner.run(models.decode_and_detect, image)
    events = service.stream_matches(
        photo,
        detections,
        top_k,
        models=models,
        runner=runner,
        qdrant=qdrant,
        collection=qdrant_settings.COLLECTION,
        session=session,
        storage=storage,
    )
    # Tells nginx to pass each line on at once instead of collecting them.
    return NDJSONResponse(events, headers={"X-Accel-Buffering": "no"})


@router.get("/categories", summary="Categories the detector can recognise")
async def categories(models: ModelsDep) -> CategoriesResponse:
    return CategoriesResponse(categories=models.categories)
