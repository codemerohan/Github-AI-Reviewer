from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkflowMetrics:
    load_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    retrieved_documents: int = 0

