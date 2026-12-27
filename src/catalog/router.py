"""Products and their photos. There is no login yet, so these endpoints must only be
reachable from your own machine (see frontend/nginx.conf and docker-compose.yml)."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from src.catalog import service
from src.catalog.config import catalog_settings
from src.catalog.constants import (
    DEFAULT_PAGE_SIZE,
    MAX_PAGE_SIZE,
    Category,
    PhotoKind,
    PhotoStatus,
)
from src.catalog.dependencies import PhotoDep, ProductDep
from src.catalog.exceptions import InvalidPhotoState, PhotoNotUploaded, UploadTooLarge
from src.catalog.schemas import (
    PhotoCreate,
    PhotoCreateResponse,
    PhotoResponse,
    ProductCreate,
    ProductDetail,
    ProductPage,
    ProductResponse,
    ProductSummary,
    ProductUpdate,
    UploadTarget,
)
from src.database import DbSession
from src.exceptions import ErrorResponse
from src.indexing import service as indexing_service
from src.indexing.dependencies import QueueDep
from src.storage.dependencies import StorageDep
from src.storage.service import ObjectStorage
from src.vector_store import service as vector_store_service
from src.vector_store.config import qdrant_settings
from src.vector_store.dependencies import QdrantDep

router = APIRouter(prefix="/products", tags=["products"])

NOT_FOUND: dict = {status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}}


async def _photo_response(photo: service.Photo, storage: ObjectStorage) -> PhotoResponse:
    response = PhotoResponse.model_validate(photo)
    if photo.size_bytes is not None:  # known only once the upload is confirmed
        response.image_url = await storage.public_url(photo.storage_key)
    return response


async def _photo_responses(
    session: AsyncSession, storage: ObjectStorage, kind: PhotoKind, product: ProductDep
) -> list[PhotoResponse]:
    photos = await service.list_photos(session, kind, product.id)
    return [await _photo_response(photo, storage) for photo in photos]


@router.post("", status_code=status.HTTP_201_CREATED, summary="Create a product")
async def create_product(payload: ProductCreate, session: DbSession) -> ProductResponse:
    product = await service.create_product(session, name=payload.name, category=payload.category)
    await session.commit()
    return ProductResponse.model_validate(product)


@router.get("", summary="List products", description="Newest first, with photo counts.")
async def list_products(
    session: DbSession,
    storage: StorageDep,
    category: Category | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ProductPage:
    products, total = await service.list_products(
        session, category=category, limit=limit, offset=offset
    )
    summaries = await service.summarize(session, [p.id for p in products])
    items = []
    for product in products:
        summary = summaries[product.id]
        cover_key = summary.pop("cover_key")
        item = ProductSummary.model_validate(product).model_copy(update=summary)
        if cover_key:
            item.cover_url = await storage.public_url(cover_key)
        items.append(item)
    return ProductPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/{product_id}", summary="Get a product with all its photos", responses=NOT_FOUND)
async def get_product(
    product: ProductDep, session: DbSession, storage: StorageDep
) -> ProductDetail:
    return ProductDetail(
        **ProductResponse.model_validate(product).model_dump(),
        positives=await _photo_responses(session, storage, PhotoKind.POSITIVES, product),
        anchors=await _photo_responses(session, storage, PhotoKind.ANCHORS, product),
    )


@router.patch(
    "/{product_id}",
    summary="Rename a product or change its category",
    description=(
        "A new category is also given to every photo. They are processed again and are hidden "
        "from search until that finishes."
    ),
    responses={
        **NOT_FOUND,
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "A photo is being processed",
        },
    },
)
async def update_product(
    payload: ProductUpdate, product: ProductDep, session: DbSession, queue: QueueDep
) -> ProductResponse:
    to_queue: list = []
    if payload.name is not None:
        product.name = payload.name
    if payload.category is not None and payload.category != product.category:
        to_queue = await service.change_category(session, product, payload.category)
    await session.commit()  # the worker must see the new category
    for kind, photo_id in to_queue:
        await indexing_service.enqueue_photo(queue, kind, photo_id)
    await session.refresh(product)
    return ProductResponse.model_validate(product)


@router.delete(
    "/{product_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a product and all its photos",
    description="Removes the vectors, the photo rows and the product, then the stored files.",
    responses=NOT_FOUND,
)
async def delete_product(
    product: ProductDep,
    session: DbSession,
    storage: StorageDep,
    qdrant: QdrantDep,
    background: BackgroundTasks,
) -> Response:
    await service.lock_product(session, product.id)
    positives = await service.list_photos(session, PhotoKind.POSITIVES, product.id)
    anchors = await service.list_photos(session, PhotoKind.ANCHORS, product.id)
    # Index first, then the rows: if this fails halfway, a row without a point is
    # harmless, and a worker that finishes later sees no row and removes its own point.
    await vector_store_service.delete_images(
        qdrant, qdrant_settings.COLLECTION, [photo.id for photo in positives]
    )
    await service.delete_product(session, product.id)
    await session.commit()
    # Losing these only leaves orphan files; nothing user-visible depends on them.
    for photo in [*positives, *anchors]:
        background.add_task(storage.delete, photo.storage_key)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{product_id}/{kind}",
    status_code=status.HTTP_201_CREATED,
    summary="Start a photo upload",
    description=(
        "Creates a `pending` photo with the product's category and returns a presigned upload. "
        "The client uploads the file straight to object storage, then calls `.../complete`."
    ),
    responses={
        **NOT_FOUND,
        status.HTTP_409_CONFLICT: {"model": ErrorResponse, "description": "Already added"},
        status.HTTP_413_CONTENT_TOO_LARGE: {"model": ErrorResponse, "description": "Too large"},
    },
)
async def create_photo(
    kind: PhotoKind,
    payload: PhotoCreate,
    product: ProductDep,
    session: DbSession,
    storage: StorageDep,
) -> PhotoCreateResponse:
    # Early answer based on the size the client claims; storage enforces the real one.
    if payload.size_bytes > catalog_settings.MAX_UPLOAD_BYTES:
        raise UploadTooLarge(catalog_settings.MAX_UPLOAD_BYTES)
    photo = await service.create_pending_photo(
        session, kind, product, content_type=payload.content_type, sha256=payload.sha256
    )
    upload = await storage.presigned_upload(
        photo.storage_key, payload.content_type, catalog_settings.MAX_UPLOAD_BYTES
    )
    await session.commit()
    return PhotoCreateResponse(
        photo=await _photo_response(photo, storage),
        upload=UploadTarget(
            url=upload.url,
            fields=upload.fields,
            max_bytes=catalog_settings.MAX_UPLOAD_BYTES,
            expires_at=upload.expires_at,
        ),
    )


@router.post(
    "/{product_id}/{kind}/{photo_id}/complete",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Confirm an upload and queue it",
    description=(
        "Checks the file is in storage and queues its job: embedding for a positive, finding "
        "the item for an anchor. Also retries a `failed` photo."
    ),
    responses={
        **NOT_FOUND,
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "Not uploaded yet, or already processing/finished",
        },
    },
)
async def complete_upload(
    kind: PhotoKind, photo: PhotoDep, session: DbSession, storage: StorageDep, queue: QueueDep
) -> PhotoResponse:
    if photo.status not in {PhotoStatus.PENDING, PhotoStatus.FAILED}:
        raise InvalidPhotoState(f"Photo is already {photo.status}")
    info = await storage.head(photo.storage_key)
    if info is None:
        raise PhotoNotUploaded()

    photo = await service.mark_uploaded(
        session, photo, size_bytes=info.size_bytes, content_type=info.content_type
    )
    await session.commit()  # the worker must see the row before the job can run
    await indexing_service.enqueue_photo(queue, kind, photo.id)
    return await _photo_response(photo, storage)


@router.delete(
    "/{product_id}/{kind}/{photo_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete one photo",
    responses=NOT_FOUND,
)
async def delete_photo(
    kind: PhotoKind,
    photo: PhotoDep,
    session: DbSession,
    storage: StorageDep,
    qdrant: QdrantDep,
    background: BackgroundTasks,
) -> Response:
    if kind is PhotoKind.POSITIVES:
        await vector_store_service.delete_images(qdrant, qdrant_settings.COLLECTION, [photo.id])
    await service.delete_photo(session, kind, photo.id)
    await session.commit()
    background.add_task(storage.delete, photo.storage_key)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
