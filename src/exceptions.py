from typing import Any

from fastapi import HTTPException, status

from src.models import CustomModel


class ErrorResponse(CustomModel):
    detail: str


class DetailedHTTPException(HTTPException):
    STATUS_CODE = status.HTTP_500_INTERNAL_SERVER_ERROR
    DETAIL = "Server error"

    def __init__(self, detail: str | None = None, **kwargs: Any) -> None:
        super().__init__(status_code=self.STATUS_CODE, detail=detail or self.DETAIL, **kwargs)


class BadRequest(DetailedHTTPException):
    STATUS_CODE = status.HTTP_400_BAD_REQUEST
    DETAIL = "Bad request"


class ServiceUnavailable(DetailedHTTPException):
    STATUS_CODE = status.HTTP_503_SERVICE_UNAVAILABLE
    DETAIL = "Service unavailable"
