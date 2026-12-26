from fastapi import status

from src.exceptions import DetailedHTTPException


class UnsupportedImageType(DetailedHTTPException):
    STATUS_CODE = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    DETAIL = "Unsupported image type"


class ImageTooLarge(DetailedHTTPException):
    STATUS_CODE = status.HTTP_413_CONTENT_TOO_LARGE
    DETAIL = "Image is too large"
