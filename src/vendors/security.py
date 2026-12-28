"""Password hashing and access tokens."""

from datetime import UTC, datetime, timedelta

import jwt
from fastapi.concurrency import run_in_threadpool
from pwdlib import PasswordHash

from src.vendors.config import auth_settings
from src.vendors.exceptions import InvalidToken

password_hash = PasswordHash.recommended()
# Checked when an email is unknown, so that takes as long as a wrong password does.
UNKNOWN_VENDOR_HASH = password_hash.hash("no vendor has this password")

# Argon2 is slow on purpose: in a thread, or it would freeze every search in progress.


async def hash_password(password: str) -> str:
    return await run_in_threadpool(password_hash.hash, password)


async def verify_password(plain_password: str, hashed_password: str) -> bool:
    return await run_in_threadpool(password_hash.verify, plain_password, hashed_password)


def create_access_token(vendor_id: int, expires_delta: timedelta | None = None) -> str:
    lifetime = expires_delta or timedelta(minutes=auth_settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode(
        {"sub": str(vendor_id), "exp": datetime.now(UTC) + lifetime},
        auth_settings.JWT_SECRET.get_secret_value(),
        algorithm=auth_settings.JWT_ALG,
    )


def decode_access_token(token: str) -> int:
    """The vendor's id. Raises InvalidToken if the token is expired, altered or not ours."""
    try:
        payload = jwt.decode(
            token,
            auth_settings.JWT_SECRET.get_secret_value(),
            algorithms=[auth_settings.JWT_ALG],
            options={"require": ["exp", "sub"]},
        )
        return int(payload["sub"])
    except (jwt.InvalidTokenError, ValueError) as exc:
        raise InvalidToken() from exc
