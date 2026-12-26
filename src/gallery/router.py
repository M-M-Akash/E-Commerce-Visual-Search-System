from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Query, Response, status

from src.database import DbSession
from src.exceptions import ErrorResponse
from src.gallery import service
from src.gallery.config import gallery_settings
from src.gallery.constants import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE, Category, ImageStatus
from src.gallery.dependencies import GalleryImageDep
from src.gallery.exceptions import ImageNotUploaded, InvalidImageState, UploadTooLarge
from src.gallery.models import GalleryImage
from src.gallery.schemas import (
    CreateImageRequest,
    CreateImageResponse,
    GalleryImagePage,
    GalleryImageResponse,
    GalleryStats,
    UploadTarget,
)
from src.indexing import service as indexing_service
from src.indexing.dependencies import QueueDep
from src.storage.dependencies import StorageDep
from src.storage.service import ObjectStorage
from src.vector_store import service as vector_store_service
from src.vector_store.config import qdrant_settings
from src.vector_store.dependencies import QdrantDep

router = APIRouter(prefix="/gallery", tags=["gallery"])

NOT_FOUND = {status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}}


async def _to_response(image: GalleryImage, storage: ObjectStorage) -> GalleryImageResponse:
    response = GalleryImageResponse.model_validate(image)
    if image.size_bytes is not None:  # known only once the upload is confirmed
        response.image_url = await storage.public_url(image.storage_key)
    return response


@router.post(
    "/images",
    status_code=status.HTTP_201_CREATED,
    summary="Start a gallery upload",
    responses={
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse, "description": "Too large"}
    },
    description=(
        "Creates a `pending` image and returns a presigned upload. The client uploads the "
        "file straight to object storage, then calls `POST /gallery/images/{id}/complete`."
    ),
)
async def create_image(
    payload: CreateImageRequest, session: DbSession, storage: StorageDep
) -> CreateImageResponse:
    # Early answer based on the size the client claims; storage enforces the real one.
    if payload.size_bytes > gallery_settings.MAX_UPLOAD_BYTES:
        raise UploadTooLarge(gallery_settings.MAX_UPLOAD_BYTES)
    image = await service.create_pending_image(
        session, category=payload.category, content_type=payload.content_type
    )
    upload = await storage.presigned_upload(
        image.storage_key, payload.content_type, gallery_settings.MAX_UPLOAD_BYTES
    )
    await session.commit()
    return CreateImageResponse(
        image=await _to_response(image, storage),
        upload=UploadTarget(
            url=upload.url,
            fields=upload.fields,
            max_bytes=gallery_settings.MAX_UPLOAD_BYTES,
            expires_at=upload.expires_at,
        ),
    )


@router.post(
    "/images/{image_id}/complete",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Confirm an upload and queue it for indexing",
    description=(
        "Checks the file is in storage and queues the embedding job. Also retries a "
        "`failed` image. Poll `GET /gallery/images/{id}` until `indexed` or `failed`."
    ),
    responses={
        **NOT_FOUND,
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "Not uploaded yet, or already processing/indexed",
        },
    },
)
async def complete_upload(
    image: GalleryImageDep, session: DbSession, storage: StorageDep, queue: QueueDep
) -> GalleryImageResponse:
    if image.status not in {ImageStatus.PENDING, ImageStatus.FAILED}:
        raise InvalidImageState(f"Image is already {image.status}")
    info = await storage.head(image.storage_key)
    if info is None:
        raise ImageNotUploaded()

    image = await service.mark_uploaded(
        session, image, size_bytes=info.size_bytes, content_type=info.content_type
    )
    await session.commit()  # the worker must see the row before the job can run
    await indexing_service.enqueue_index(queue, image.id)
    return await _to_response(image, storage)


@router.get(
    "/images",
    summary="List gallery images",
    description="Newest first. Filter by category and/or status.",
)
async def list_images(
    session: DbSession,
    storage: StorageDep,
    category: Category | None = None,
    image_status: Annotated[ImageStatus | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> GalleryImagePage:
    items, total = await service.list_images(
        session, category=category, status=image_status, limit=limit, offset=offset
    )
    return GalleryImagePage(
        items=[await _to_response(i, storage) for i in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/images/{image_id}", summary="Get one gallery image", responses=NOT_FOUND)
async def get_image(image: GalleryImageDep, storage: StorageDep) -> GalleryImageResponse:
    return await _to_response(image, storage)


@router.delete(
    "/images/{image_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a gallery image",
    description="Removes it from search immediately, then deletes the stored file.",
    responses=NOT_FOUND,
)
async def delete_image(
    image: GalleryImageDep,
    session: DbSession,
    storage: StorageDep,
    qdrant: QdrantDep,
    background: BackgroundTasks,
) -> Response:
    # Index first, then the row: if this fails halfway, a row without a point is
    # harmless, and a worker that finishes later sees no row and removes its own point.
    await vector_store_service.delete_images(qdrant, qdrant_settings.COLLECTION, [image.id])
    await service.delete_image(session, image.id)
    await session.commit()
    # Losing this only leaves an orphan file; nothing user-visible depends on it.
    background.add_task(storage.delete, image.storage_key)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/stats",
    summary="Image counts by status and category",
    description="Watch `failed` and `pending` to monitor ingestion.",
)
async def get_stats(session: DbSession) -> GalleryStats:
    total, by_status, by_category = await service.stats(session)
    return GalleryStats(total=total, by_status=by_status, by_category=by_category)
