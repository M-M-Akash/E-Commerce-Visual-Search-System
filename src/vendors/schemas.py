from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, ConfigDict, EmailStr, Field, SecretStr, StringConstraints

from src.models import CustomModel

VendorName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class VendorCreate(CustomModel):
    name: VendorName = Field(description="Name of the shop")
    email: Annotated[EmailStr, AfterValidator(str.lower)]
    # The maximum keeps anyone from making the server hash megabytes.
    password: SecretStr = Field(min_length=8, max_length=128)


class VendorResponse(CustomModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    created_at: datetime


class Token(CustomModel):
    access_token: str
    token_type: str = "bearer"
