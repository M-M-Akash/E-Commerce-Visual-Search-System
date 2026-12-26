from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GalleryConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GALLERY_", env_file=".env", extra="ignore")

    # Off by default: these endpoints have no authentication yet. Turns on /gallery and /ui.
    API_ENABLED: bool = False

    # Enforced by object storage itself via the presigned POST policy.
    MAX_UPLOAD_BYTES: int = Field(default=20 * 1024 * 1024, ge=1)


gallery_settings = GalleryConfig()
