"""
Configuration module for Enterprise Document Intelligence.

Loads all application settings from environment variables using Pydantic
BaseSettings. Values are read from a .env file at the project root via
python-dotenv integration.
"""

from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root is three levels up from this file: src/config/settings.py → project root
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    All fields have sensible defaults matching .env.example so the app
    can start with zero configuration for local development.
    """

    # --- Ollama LLM Configuration ---
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "mistral"

    # --- Embedding Model ---
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # --- FAISS Vector Store ---
    FAISS_INDEX_PATH: str = "data/faiss_index"
    DOCS_PATH: str = "data/documents"

    # --- Text Chunking ---
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100

    # --- Upload Limits ---
    MAX_UPLOAD_SIZE_MB: int = 50

    # --- Retrieval ---
    TOP_K: int = 4

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    @property
    def max_upload_size_bytes(self) -> int:
        """Return the maximum upload size converted to bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def faiss_index_abs_path(self) -> Path:
        """Return the absolute path to the FAISS index directory."""
        path = Path(self.FAISS_INDEX_PATH)
        if not path.is_absolute():
            return PROJECT_ROOT / path
        return path

    @property
    def docs_abs_path(self) -> Path:
        """Return the absolute path to the documents directory."""
        path = Path(self.DOCS_PATH)
        if not path.is_absolute():
            return PROJECT_ROOT / path
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Create and cache a singleton Settings instance.

    Uses lru_cache so the .env file is read only once and the same
    Settings object is reused throughout the application lifetime.

    Returns:
        Settings: The cached application settings instance.
    """
    return Settings()
