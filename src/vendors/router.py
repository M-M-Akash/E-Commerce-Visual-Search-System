from typing import Annotated

from fastapi import APIRouter, Depends, status
from fastapi.security import OAuth2PasswordRequestForm

from src.database import DbSession
from src.exceptions import ErrorResponse
from src.vendors import security, service
from src.vendors.dependencies import CurrentVendor
from src.vendors.schemas import Token, VendorCreate, VendorResponse

router = APIRouter(prefix="/vendors", tags=["vendors"])

UNAUTHORIZED: dict = {status.HTTP_401_UNAUTHORIZED: {"model": ErrorResponse}}


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    summary="Sign up",
    responses={status.HTTP_409_CONFLICT: {"model": ErrorResponse, "description": "Email taken"}},
)
async def create_vendor(payload: VendorCreate, session: DbSession) -> VendorResponse:
    vendor = await service.create_vendor(
        session,
        name=payload.name,
        email=payload.email,
        password=payload.password.get_secret_value(),
    )
    await session.commit()
    return VendorResponse.model_validate(vendor)


@router.post(
    "/token",
    summary="Log in",
    description="`username` is the email. Send the token as `Authorization: Bearer <token>`.",
    responses=UNAUTHORIZED,
)
async def log_in(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], session: DbSession
) -> Token:
    vendor = await service.authenticate(session, email=form.username, password=form.password)
    return Token(access_token=security.create_access_token(vendor.id))


@router.get("/me", summary="The logged-in vendor", responses=UNAUTHORIZED)
async def get_me(vendor: CurrentVendor) -> VendorResponse:
    return VendorResponse.model_validate(vendor)
