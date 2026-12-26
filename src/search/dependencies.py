from typing import Annotated

from fastapi import Depends, File, UploadFile

from src.search.config import search_settings
from src.search.exceptions import ImageTooLarge, UnsupportedImageType


async def valid_query_image(
    image: Annotated[UploadFile, File(description="Photo to search with (JPEG, PNG or WebP)")],
) -> bytes:
    """Validate the upload's type and size and return its raw bytes."""
    if image.content_type not in search_settings.ALLOWED_CONTENT_TYPES:
        raise UnsupportedImageType()

    limit = search_settings.MAX_UPLOAD_BYTES
    if image.size is not None and image.size > limit:
        raise ImageTooLarge()
    data = await image.read(limit + 1)
    if len(data) > limit:
        raise ImageTooLarge()
    return data


QueryImageDep = Annotated[bytes, Depends(valid_query_image)]
