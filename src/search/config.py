from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SearchConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SEARCH_", env_file=".env", extra="ignore")

    # Matches scoring this or lower (cosine similarity, -1 to 1) are not returned, unless the
    # live encoder version has its own minimum.
    MIN_SCORE: float = Field(default=0.3, ge=-1.0, le=1.0)
    MAX_UPLOAD_BYTES: int = Field(default=10 * 1024 * 1024, ge=1)
    ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/png", "image/webp"})


search_settings = SearchConfig()
