from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "flyrank-capstone-imagerelevance"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = "sqlite:///./imagerelevance.db"

    ai_provider: Literal["gemini", "deterministic"] = "deterministic"
    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    gemini_vision_model: str = "gemini-2.5-flash"
    gemini_embed_model: str = "gemini-embedding-001"

    min_vision_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    min_similarity_threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    max_batch_retries: int = Field(default=3, ge=1, le=10)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0, le=30.0)

    daily_budget_usd: float = Field(default=1.0, ge=0.0)
    max_ai_calls_per_run: int = Field(default=250, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
