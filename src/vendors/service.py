from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.vendors import security
from src.vendors.exceptions import EmailTaken, WrongCredentials
from src.vendors.models import Vendor


async def create_vendor(session: AsyncSession, *, name: str, email: str, password: str) -> Vendor:
    vendor = Vendor(name=name, email=email, password_hash=await security.hash_password(password))
    session.add(vendor)
    try:
        await session.flush()
    except IntegrityError as exc:
        raise EmailTaken() from exc
    await session.refresh(vendor)  # load server-side defaults (timestamps)
    return vendor


async def get_vendor(session: AsyncSession, vendor_id: int) -> Vendor | None:
    return await session.get(Vendor, vendor_id)


async def get_by_email(session: AsyncSession, email: str) -> Vendor | None:
    return await session.scalar(select(Vendor).where(Vendor.email == email.strip().lower()))


async def authenticate(session: AsyncSession, *, email: str, password: str) -> Vendor:
    vendor = await get_by_email(session, email)
    hashed = vendor.password_hash if vendor else security.UNKNOWN_VENDOR_HASH
    matches = await security.verify_password(password, hashed)
    if vendor is None or not matches:
        raise WrongCredentials()
    return vendor
