"""Application configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for the University Student Services Assistant."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    admin_api_key: str = "admin123"

    sqlite_db_path: str = str(BASE_DIR / "data" / "university.db")
    chroma_db_path: str = str(BASE_DIR / "data" / "chroma_db")
    docs_dir: str = str(BASE_DIR / "data" / "docs")

    embedding_model: str = "all-MiniLM-L6-v2"
    top_k_retrieval: int = 8
    min_relevance_score: float = 0.25
    chunk_size: int = 900
    chunk_overlap: int = 150

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
