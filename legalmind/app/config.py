from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/legalmind"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "legalmind_docs"
    storage_path: str = "./storage/pdfs"
    jwt_secret: str = "change_this_to_a_random_string"
    environment: str = "development"


@lru_cache
def get_settings() -> Settings:
    return Settings()
