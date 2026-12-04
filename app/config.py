"""Configuration for Incremental Hybrid RAG & Evaluation Engine."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Incremental Hybrid RAG & Search Evaluation Engine"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    database_url: str = "sqlite:///./hybrid_rag.db"
    rrf_k: int = 60

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a Gemini API key is available."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


@lru_cache
def get_settings() -> Settings:
    """Return cached configuration."""
    return Settings()
