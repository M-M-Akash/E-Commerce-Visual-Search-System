"""Products and their two photos. There is no login yet, so these endpoints must only be
reachable from your own machine (see frontend/nginx.conf and docker-compose.yml)."""

from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Query, Response, status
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
from src.catalog.models import PositiveImage, Product
from src.catalog.schemas import (
    AnchorResponse,
    PhotoCreate,
    PhotoCreateResponse,
    PositiveResponse,
    ProductCreate,
    ProductPage,
    ProductResponse,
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


async def _photo_response(
    photo: service.Photo, storage: ObjectStorage
) -> PositiveResponse | AnchorResponse:
    schema = PositiveResponse if isinstance(photo, PositiveImage) else AnchorResponse
    response = schema.model_validate(photo)
    if photo.size_bytes is not None:  # known only once the upload is confirmed
        response.image_url = await storage.public_url(photo.storage_key)
    return response


async def _product_responses(
    session: AsyncSession, storage: ObjectStorage, products: Sequence[Product]
) -> list[ProductResponse]:
    photos = await service.get_photos(session, [product.id for product in products])
    return [
        ProductResponse(
            id=product.id,
            name=product.name,
            category=product.category,
            created_at=product.created_at,
            updated_at=product.updated_at,
            **{
                kind.value: await _photo_response(photo, storage)
                for kind, photo in photos[product.id].items()
            },
        )
        for product in products
    ]


@router.post("", status_code=status.HTTP_201_CREATED, summary="Create a product")
async def create_product(
    payload: ProductCreate, session: DbSession, storage: StorageDep
) -> ProductResponse:
    product = await service.create_product(session, name=payload.name, category=payload.category)
    await session.commit()
    [response] = await _product_responses(session, storage, [product])
    return response


@router.get("", summary="List products", description="Newest first, with their photos.")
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
    items = await _product_responses(session, storage, products)
    return ProductPage(items=items, total=total, limit=limit, offset=offset)


@router.get("/{product_id}", summary="Get a product with its photos", responses=NOT_FOUND)
async def get_product(
    product: ProductDep, session: DbSession, storage: StorageDep
) -> ProductResponse:
    [response] = await _product_responses(session, storage, [product])
    return response


@router.patch(
    "/{product_id}",
    summary="Rename a product or change its category",
    description="A new category also moves both photos' files. The product stays searchable.",
    responses={
        **NOT_FOUND,
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "Its positive is being processed",
        },
    },
)
async def update_product(
    payload: ProductUpdate,
    product: ProductDep,
    session: DbSession,
    storage: StorageDep,
    qdrant: QdrantDep,
) -> ProductResponse:
    await service.lock_product(session, product)
    if payload.name is not None:
        product.name = payload.name
    old_keys = []
    if payload.category is not None and payload.category != product.category:
        photos = await service.change_category(session, product, payload.category)
        for kind, photo in photos.items():
            if photo.size_bytes is None:
                continue  # still uploading to the old folder; `complete` will move it
            # Copy now and delete after the commit: the row's file exists at any moment.
            new_key = service.current_storage_key(kind, photo)
            await storage.copy(photo.storage_key, new_key)
            old_keys.append(photo.storage_key)
            photo.storage_key = new_key
        positive = photos.get(PhotoKind.POSITIVE)
        if positive and positive.status == PhotoStatus.INDEXED:  # otherwise its job will do it
            await vector_store_service.set_category(
                qdrant,
                qdrant_settings.COLLECTION,
                image_id=positive.id,
                category=positive.category,
                storage_key=positive.storage_key,
            )
    await session.commit()
    for key in old_keys:
        await storage.delete(key)
    await session.refresh(product)  # the database set `updated_at`
    [response] = await _product_responses(session, storage, [product])
    return response


@router.delete(
    "/{product_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a product and its photos",
    description="Removes the vector, the rows and the stored files.",
    responses=NOT_FOUND,
)
async def delete_product(
    product: ProductDep, session: DbSession, storage: StorageDep, qdrant: QdrantDep
) -> Response:
    await service.lock_product(session, product)
    photos = (await service.get_photos(session, [product.id]))[product.id]
    # Index first: a row without a point is harmless, and a worker that finishes later sees
    # no row and removes its own point. Files last, but before the commit: the uncommitted
    # row blocks adding the same photo again, and if storage fails the delete can be retried.
    if positive := photos.get(PhotoKind.POSITIVE):
        await vector_store_service.delete_image(qdrant, qdrant_settings.COLLECTION, positive.id)
    await service.delete_product(session, product.id)
    for photo in photos.values():
        await storage.delete(photo.storage_key)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{product_id}/{kind}",
    status_code=status.HTTP_201_CREATED,
    summary="Start a photo upload",
    description=(
        "Creates the product's positive or anchor and returns a presigned upload. The client "
        "uploads the file straight to object storage, then calls `.../complete`."
    ),
    responses={
        **NOT_FOUND,
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "The product already has one, or another product uses this file",
        },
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
    photo, replaced_keys = await service.create_pending_photo(
        session, kind, product, content_type=payload.content_type, sha256=payload.sha256
    )
    upload = await storage.presigned_upload(
        photo.storage_key, payload.content_type, catalog_settings.MAX_UPLOAD_BYTES
    )
    for key in replaced_keys:  # the unfinished upload may have got as far as the bucket
        await storage.delete(key)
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
    "/{product_id}/{kind}/complete",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Confirm an upload",
    description=(
        "Checks the file is in storage. That finishes an anchor; a positive is queued to be "
        "embedded. Also retries a `failed` positive."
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
) -> PositiveResponse | AnchorResponse:
    await session.refresh(photo, with_for_update=True)
    if isinstance(photo, PositiveImage):
        if photo.status not in {PhotoStatus.PENDING, PhotoStatus.FAILED}:
            raise InvalidPhotoState(f"Photo is already {photo.status}")
    elif photo.size_bytes is not None:
        raise InvalidPhotoState("Photo is already uploaded")
    uploaded_key = photo.storage_key
    info = await storage.head(uploaded_key)
    if info is None:
        raise PhotoNotUploaded()

    key = service.current_storage_key(kind, photo)
    if key != uploaded_key:  # the category changed during the upload
        await storage.copy(uploaded_key, key)
    await service.mark_uploaded(session, photo, size_bytes=info.size_bytes, storage_key=key)
    await session.commit()  # the worker must see the row before the job can run
    if key != uploaded_key:
        await storage.delete(uploaded_key)
    if kind is PhotoKind.POSITIVE:
        await indexing_service.enqueue_positive(queue, photo.id)
    return await _photo_response(photo, storage)


@router.delete(
    "/{product_id}/{kind}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete one photo, for example to replace it",
    responses=NOT_FOUND,
)
async def delete_photo(
    kind: PhotoKind, photo: PhotoDep, session: DbSession, storage: StorageDep, qdrant: QdrantDep
) -> Response:
    # The same order as in delete_product, for the same reasons.
    if kind is PhotoKind.POSITIVE:
        await vector_store_service.delete_image(qdrant, qdrant_settings.COLLECTION, photo.id)
    await service.delete_photo(session, photo)
    await storage.delete(photo.storage_key)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
