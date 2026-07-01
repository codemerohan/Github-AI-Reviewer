from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from langchain_core.documents import Document


@dataclass(frozen=True)
class ScoredDocument:
    document: Document
    score: float
    source: str


class BM25Retriever:
    """Small BM25 implementation for lexical code search without extra services."""

    def __init__(self, documents: Iterable[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self.tokens = [self._tokenize(doc.page_content) for doc in self.documents]
        self.avg_doc_length = sum(len(tokens) for tokens in self.tokens) / max(
            len(self.tokens),
            1,
        )
        self.doc_frequencies: Counter[str] = Counter()
        for tokens in self.tokens:
            self.doc_frequencies.update(set(tokens))

    def search(self, query: str, top_k: int) -> list[ScoredDocument]:
        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        results: list[ScoredDocument] = []
        doc_count = max(len(self.documents), 1)
        for doc, tokens in zip(self.documents, self.tokens):
            frequencies = Counter(tokens)
            doc_len = len(tokens) or 1
            score = 0.0
            for term in query_terms:
                if term not in frequencies:
                    continue
                df = self.doc_frequencies.get(term, 0)
                idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
                numerator = frequencies[term] * (self.k1 + 1)
                denominator = frequencies[term] + self.k1 * (
                    1 - self.b + self.b * doc_len / max(self.avg_doc_length, 1)
                )
                score += idf * numerator / denominator
            if score > 0:
                results.append(ScoredDocument(doc, score, "bm25"))

        return sorted(results, key=lambda item: item.score, reverse=True)[:top_k]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+", text.lower())

