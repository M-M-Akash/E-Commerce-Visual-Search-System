from fastapi import status

from src.exceptions import DetailedHTTPException


class Unauthorized(DetailedHTTPException):
    STATUS_CODE = status.HTTP_401_UNAUTHORIZED

    def __init__(self) -> None:
        super().__init__(headers={"WWW-Authenticate": "Bearer"})


class InvalidToken(Unauthorized):
    DETAIL = "Invalid or expired token"


class WrongCredentials(Unauthorized):
    DETAIL = "Wrong email or password"


class EmailTaken(DetailedHTTPException):
    STATUS_CODE = status.HTTP_409_CONFLICT
    DETAIL = "This email is already registered"
