from sqlalchemy import BigInteger, Identity, String
from sqlalchemy.orm import Mapped, mapped_column

from src.database import Base, TimestampMixin


class Vendor(TimestampMixin, Base):
    """A shop with a login. It owns products; nobody else can see or change them."""

    __tablename__ = "vendor"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str] = mapped_column(String(320), unique=True)  # lower case
    password_hash: Mapped[str] = mapped_column(String(255))
