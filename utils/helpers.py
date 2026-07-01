from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from typing import Any, Iterator

from github_ai_reviewer.config import settings


def configure_langsmith() -> None:
    """Enable LangSmith tracing through standard LangChain environment variables."""
    if settings.enable_langsmith_tracing:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.langsmith_project)
        if settings.langsmith_api_key:
            os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key)


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    payload = {"latency_ms": 0.0}
    started = time.perf_counter()
    try:
        yield payload
    finally:
        payload["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)


def json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if hasattr(value, "page_content"):
        return {
            "page_content": value.page_content,
            "metadata": getattr(value, "metadata", {}),
        }
    return value

