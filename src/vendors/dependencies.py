from typing import Annotated

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer

from src.database import DbSession
from src.vendors import security, service
from src.vendors.exceptions import InvalidToken
from src.vendors.models import Vendor

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/vendors/token")


async def get_current_vendor(
    token: Annotated[str, Depends(oauth2_scheme)], session: DbSession
) -> Vendor:
    vendor = await service.get_vendor(session, security.decode_access_token(token))
    if vendor is None:  # removed since the token was made
        raise InvalidToken()
    return vendor


CurrentVendor = Annotated[Vendor, Depends(get_current_vendor)]
