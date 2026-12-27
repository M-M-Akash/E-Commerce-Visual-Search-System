from fastapi import status

from src.exceptions import DetailedHTTPException


class ProductNotFound(DetailedHTTPException):
    STATUS_CODE = status.HTTP_404_NOT_FOUND
    DETAIL = "Product not found"


class PhotoNotFound(DetailedHTTPException):
    STATUS_CODE = status.HTTP_404_NOT_FOUND
    DETAIL = "Photo not found"


class PhotoNotUploaded(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "No file has been uploaded for this photo yet"


class DuplicatePhoto(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "This photo has already been added"


class PhotoExists(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT

    def __init__(self, kind: str) -> None:
        super().__init__(f"This product already has its {kind} image. Delete it to add another")


class UploadTooLarge(DetailedHTTPException):
    STATUS_CODE = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"File is too large. The limit is {max_bytes / 1024 / 1024:g} MB")


class InvalidPhotoState(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "The photo is not in a state that allows this action"


class ProductBusy(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "This product's photo is being processed. Try again in a moment"
