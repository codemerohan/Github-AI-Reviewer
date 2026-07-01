from __future__ import annotations

import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from github_ai_reviewer.config import settings
from github_ai_reviewer.rag.embeddings import get_embedding_model


class VectorStoreManager:
    """Create, persist, and reload FAISS indexes for repository chunks."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir or settings.data_dir / "vectorstores"

    def create_index(self, repo_key: str, documents: list[Document]) -> FAISS:
        if not documents:
            raise ValueError("Cannot create a vector store without documents.")
        vector_store = FAISS.from_documents(documents, get_embedding_model())
        self.save_index(repo_key, vector_store, documents)
        return vector_store

    def save_index(
        self,
        repo_key: str,
        vector_store: FAISS,
        documents: list[Document],
    ) -> None:
        index_dir = self._index_dir(repo_key)
        index_dir.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(index_dir))
        with (index_dir / "documents.jsonl").open("w", encoding="utf-8") as handle:
            for document in documents:
                handle.write(
                    json.dumps(
                        {
                            "page_content": document.page_content,
                            "metadata": document.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def load_index(self, repo_key: str) -> tuple[FAISS, list[Document]] | None:
        index_dir = self._index_dir(repo_key)
        if not (index_dir / "index.faiss").exists():
            return None
        vector_store = FAISS.load_local(
            str(index_dir),
            get_embedding_model(),
            allow_dangerous_deserialization=True,
        )
        return vector_store, self.load_documents(repo_key)

    def load_documents(self, repo_key: str) -> list[Document]:
        documents_path = self._index_dir(repo_key) / "documents.jsonl"
        if not documents_path.exists():
            return []
        documents: list[Document] = []
        with documents_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                payload = json.loads(line)
                documents.append(
                    Document(
                        page_content=payload["page_content"],
                        metadata=payload.get("metadata", {}),
                    )
                )
        return documents

    def _index_dir(self, repo_key: str) -> Path:
        safe_key = repo_key.replace("/", "__").replace("\\", "__")
        return self.base_dir / safe_key

