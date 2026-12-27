from typing import Annotated
from uuid import UUID

from fastapi import Depends

from src.catalog import service
from src.catalog.constants import PhotoKind
from src.catalog.exceptions import PhotoNotFound, ProductNotFound
from src.catalog.models import AnchorImage, PositiveImage, Product
from src.database import DbSession


async def valid_product_id(product_id: UUID, session: DbSession) -> Product:
    product = await service.get_product(session, product_id)
    if product is None:
        raise ProductNotFound()
    return product


ProductDep = Annotated[Product, Depends(valid_product_id)]


async def valid_photo_id(
    kind: PhotoKind, photo_id: UUID, product: ProductDep, session: DbSession
) -> PositiveImage | AnchorImage:
    photo = await service.get_photo(session, kind, photo_id)
    if photo is None or photo.product_id != product.id:
        raise PhotoNotFound()
    return photo


PhotoDep = Annotated[PositiveImage | AnchorImage, Depends(valid_photo_id)]
