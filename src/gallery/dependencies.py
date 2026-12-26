from typing import Annotated
from uuid import UUID

from fastapi import Depends

from src.database import DbSession
from src.gallery import service
from src.gallery.exceptions import GalleryImageNotFound
from src.gallery.models import GalleryImage


async def valid_image_id(image_id: UUID, session: DbSession) -> GalleryImage:
    image = await service.get_image(session, image_id)
    if image is None:
        raise GalleryImageNotFound()
    return image


GalleryImageDep = Annotated[GalleryImage, Depends(valid_image_id)]
