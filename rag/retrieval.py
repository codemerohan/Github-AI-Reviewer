from __future__ import annotations

import time
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from github_ai_reviewer.config import settings
from github_ai_reviewer.rag.bm25 import BM25Retriever


@dataclass(frozen=True)
class RetrievalResult:
    documents: list[Document]
    references: list[dict]
    latency_ms: float


class HybridRetriever:
    """Blend FAISS semantic retrieval with BM25 lexical retrieval."""

    def __init__(self, vector_store: FAISS, documents: list[Document]):
        self.vector_store = vector_store
        self.documents = documents
        self.bm25 = BM25Retriever(documents)

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        started = time.perf_counter()
        k = top_k or settings.top_k
        candidate_k = max(k * 3, 12)

        merged: dict[str, tuple[Document, float]] = {}

        for doc, score in self._vector_search(query, candidate_k):
            key = self._document_key(doc)
            normalized = self._normalize_vector_score(float(score))
            merged[key] = (doc, max(merged.get(key, (doc, 0.0))[1], normalized * settings.vector_weight))
            doc.metadata["faiss_score"] = round(normalized, 4)

        for item in self.bm25.search(query, candidate_k):
            key = self._document_key(item.document)
            normalized = min(item.score / 10.0, 1.0)
            current = merged.get(key, (item.document, 0.0))[1]
            merged[key] = (
                item.document,
                max(current, normalized * settings.bm25_weight),
            )
            item.document.metadata["bm25_score"] = round(item.score, 4)

        ranked = sorted(merged.values(), key=lambda item: item[1], reverse=True)[:k]
        documents = []
        for doc, score in ranked:
            doc.metadata["retrieval_score"] = round(score, 4)
            documents.append(doc)

        return RetrievalResult(
            documents=documents,
            references=self._references(documents),
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    def _vector_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        try:
            return self.vector_store.similarity_search_with_relevance_scores(query, k=k)
        except Exception:
            return self.vector_store.similarity_search_with_score(query, k=k)

    @staticmethod
    def _normalize_vector_score(score: float) -> float:
        if 0 <= score <= 1:
            return score
        return 1 / (1 + max(score, 0))

    @staticmethod
    def _document_key(document: Document) -> str:
        metadata = document.metadata or {}
        return f"{metadata.get('path')}:{metadata.get('chunk_id')}"

    @staticmethod
    def _references(documents: list[Document]) -> list[dict]:
        refs = []
        for document in documents:
            metadata = document.metadata or {}
            refs.append(
                {
                    "path": metadata.get("path"),
                    "language": metadata.get("language"),
                    "start_line": metadata.get("start_line"),
                    "end_line": metadata.get("end_line"),
                    "source": metadata.get("source"),
                    "retrieval_score": metadata.get("retrieval_score"),
                    "faiss_score": metadata.get("faiss_score"),
                    "bm25_score": metadata.get("bm25_score"),
                }
            )
        return refs

