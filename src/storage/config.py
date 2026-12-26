from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class StorageConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STORAGE_", env_file=".env", extra="ignore")

    # Blank means AWS S3. Set it only for another S3-compatible provider.
    ENDPOINT_URL: str | None = None
    # Host that browsers/clients use, if it differs from ENDPOINT_URL (e.g. the API runs
    # inside docker and reaches storage by an internal host name).
    PUBLIC_ENDPOINT_URL: str | None = None
    REGION: str = "us-east-1"
    # Leave unset on AWS to use the instance/task role via botocore's credential chain.
    ACCESS_KEY_ID: SecretStr | None = None
    SECRET_ACCESS_KEY: SecretStr | None = None
    BUCKET: str  # no default: bucket names are global, a guess may be someone else's

    # If set, image URLs are CDN_BASE_URL/<key> (public CDN in front of the bucket)
    # instead of presigned GET URLs.
    CDN_BASE_URL: str | None = None
    GET_URL_EXPIRES_SECONDS: int = Field(default=3600, ge=60)
    UPLOAD_URL_EXPIRES_SECONDS: int = Field(default=900, ge=60)

    @field_validator(
        "ENDPOINT_URL",
        "PUBLIC_ENDPOINT_URL",
        "CDN_BASE_URL",
        "ACCESS_KEY_ID",
        "SECRET_ACCESS_KEY",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if value == "" else value


storage_settings = StorageConfig()
