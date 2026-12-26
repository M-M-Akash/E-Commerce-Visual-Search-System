from fastapi import status

from src.exceptions import DetailedHTTPException


class InvalidImage(DetailedHTTPException):
    STATUS_CODE = status.HTTP_422_UNPROCESSABLE_CONTENT
    DETAIL = "The uploaded file could not be decoded as an image"
