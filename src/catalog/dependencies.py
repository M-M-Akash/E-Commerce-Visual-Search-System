from typing import Annotated

from fastapi import Depends, Path

from src.catalog import service
from src.catalog.constants import PhotoKind
from src.catalog.exceptions import PhotoNotFound, ProductNotFound
from src.catalog.models import AnchorImage, PositiveImage, Product
from src.database import DbSession
from src.vendors.dependencies import CurrentVendor

MAX_BIGINT = 2**63 - 1  # Postgres rejects anything larger with an error, not "not found"


async def valid_product_id(
    product_id: Annotated[int, Path(ge=1, le=MAX_BIGINT)],
    vendor: CurrentVendor,
    session: DbSession,
) -> Product:
    """Another vendor's product is "not found" too: ids are easy to guess."""
    product = await service.get_product(session, product_id, vendor.id)
    if product is None:
        raise ProductNotFound()
    return product


ProductDep = Annotated[Product, Depends(valid_product_id)]


async def valid_photo(
    kind: PhotoKind, product: ProductDep, session: DbSession
) -> PositiveImage | AnchorImage:
    photo = await service.get_photo(session, kind, product.id)
    if photo is None:
        raise PhotoNotFound()
    return photo


PhotoDep = Annotated[PositiveImage | AnchorImage, Depends(valid_photo)]
