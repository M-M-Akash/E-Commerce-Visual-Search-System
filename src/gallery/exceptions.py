from fastapi import status

from src.exceptions import DetailedHTTPException


class GalleryImageNotFound(DetailedHTTPException):
    STATUS_CODE = status.HTTP_404_NOT_FOUND
    DETAIL = "Gallery image not found"


class ImageNotUploaded(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "No file has been uploaded for this image yet"


class UploadTooLarge(DetailedHTTPException):
    STATUS_CODE = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"File is too large. The limit is {max_bytes / 1024 / 1024:g} MB")


class InvalidImageState(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "The image is not in a state that allows this action"
