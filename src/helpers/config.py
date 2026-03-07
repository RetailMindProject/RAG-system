from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):

    # Safe defaults allow local dev/tests to run without a full .env.
    # Production should still provide explicit environment variables.
    APP_NAME: str = "Mini-RAG-App"
    APP_VERSION: str = "0.0.0"
    OPENAI_API_KEY: str = ""  # optional; required only when using OpenAI backend in runtime

    FILE_ALLOWED_TYPES: list = ["text/plain", "application/pdf"]
    FILE_MAX_SIZE: int = 25  # MB
    FILE_DEFAULT_CHUNK_SIZE: int = 1024 * 1024  # 1MB upload streaming chunk

    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DATABASE: str = "mini_rag_app"

    GENERATION_BACKEND: str = "openai"
    EMBEDDING_BACKEND: str = "openai"

    OPENAI_API_URL: Optional[str] = None
    OPENAI_API_TIMEOUT: int | float = 30
    COHERE_API_KEY: Optional[str] = None
    GOOGLE_API_KEY: Optional[str] = None

    GENERATION_MODEL_ID: Optional[str] = None
    EMBEDDING_MODEL_ID: Optional[str] = None
    EMBEDDING_MODEL_SIZE: Optional[int] = None
    INPUT_DAFAULT_MAX_CHARACTERS: Optional[int] = None
    GENERATION_DAFAULT_MAX_TOKENS: Optional[int] = None
    GENERATION_DAFAULT_TEMPERATURE: Optional[float] = None

    VECTOR_DB_BACKEND : str = "qdrant"
    VECTOR_DB_PATH : str = "qdrant_db"
    VECTOR_DB_DISTANCE_METHOD: Optional[str] = None

    PRIMARY_LANG: str = "en"
    DEFAULT_LANG: str = "en"

    # POS API Configuration
    POS_BASE_URL: Optional[str] = None
    POS_API_KEY: Optional[str] = None
    POS_TIMEOUT_SECONDS: float = 5.0

    # Rate Limiting Configuration
    RATE_LIMIT_ENABLED: int = 1  # 0 = disabled, 1 = enabled
    RATE_LIMIT_REQUESTS_PER_MINUTE: int = 30
    RATE_LIMIT_BURST: int = 5  # Additional requests allowed in burst
    REDIS_URL: Optional[str] = None  # Optional Redis URL for distributed rate limiting

    # Context store configuration (Redis-backed when REDIS_URL is set)
    CONTEXT_TTL_SECONDS: int = 15 * 60  # default 15 minutes, shared across in-memory/Redis

    # General QA behavior
    GENERAL_QA_ECHO_USER_TEXT: int = 1  # 1=include user's question in the returned note, 0=disable

    # Store Configuration
    STORE_CURRENCY: Optional[str] = None  # Currency symbol (e.g., "$", "₪", "€") for price formatting

    class Config:
        env_file = ".env"

def get_settings():
    return Settings()