from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv is optional at import time
    load_dotenv = None


if load_dotenv is not None:
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Central settings for the GitHub AI reviewer."""

    groq_api_key: str | None = os.getenv("GROQ_API_KEY")
    github_token: str | None = os.getenv("GITHUB_TOKEN")
    langsmith_api_key: str | None = os.getenv("LANGSMITH_API_KEY")
    langsmith_project: str = os.getenv("LANGSMITH_PROJECT", "github-ai-reviewer")
    enable_langsmith_tracing: bool = os.getenv(
        "ENABLE_LANGSMITH_TRACING", "false"
    ).lower() == "true"

    groq_model_name: str = os.getenv("GROQ_MODEL_NAME", "llama-3.1-8b-instant")
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )

    data_dir: Path = Path(os.getenv("GITHUB_REVIEWER_DATA_DIR", "data/github_reviewer"))
    max_file_size_bytes: int = int(os.getenv("MAX_REVIEW_FILE_SIZE_BYTES", "200000"))
    request_timeout_seconds: int = int(os.getenv("GITHUB_REQUEST_TIMEOUT_SECONDS", "30"))

    chunk_size: int = int(os.getenv("CODE_CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CODE_CHUNK_OVERLAP", "180"))
    top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))
    bm25_weight: float = float(os.getenv("BM25_WEIGHT", "0.45"))
    vector_weight: float = float(os.getenv("VECTOR_WEIGHT", "0.55"))


settings = Settings()

