"""Configuration settings for access-qa-service."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/qa_service"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Embedding model
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384

    # RAG settings
    rag_similarity_threshold: float = 0.85
    rag_top_k: int = 3

    # Cache settings
    cache_ttl_seconds: int = 3600  # 1 hour

    # Argilla settings
    argilla_url: str = ""
    argilla_api_key: str = ""
    argilla_dataset: str = "access-qa"

    # Admin auth
    admin_token: str = ""

    # Server
    host: str = "0.0.0.0"
    port: int = 8001
    debug: bool = False


settings = Settings()
