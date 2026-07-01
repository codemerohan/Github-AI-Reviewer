from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, StateGraph

from github_ai_reviewer.github.github_loader import GitHubRepositoryLoader
from github_ai_reviewer.github.parser import RepositoryFile, RepositorySummary
from github_ai_reviewer.llm.reviewer import CodeReviewer
from github_ai_reviewer.rag.chunking import CodeChunker
from github_ai_reviewer.rag.retrieval import HybridRetriever
from github_ai_reviewer.rag.vector_store import VectorStoreManager
from github_ai_reviewer.utils.helpers import configure_langsmith, timer


class ReviewState(TypedDict, total=False):
    repo_url: str
    question: str
    mode: str
    summary: RepositorySummary
    files: list[RepositoryFile]
    documents: list[Document]
    retriever: HybridRetriever
    retrieved_documents: list[Document]
    references: list[dict]
    answer: str
    metrics: dict[str, Any]


@dataclass
class WorkflowResult:
    summary: RepositorySummary
    answer: str
    references: list[dict]
    metrics: dict[str, Any]


class RepositoryReviewWorkflow:
    """Production-inspired but compact LangGraph workflow."""

    def __init__(self):
        configure_langsmith()
        self.loader = GitHubRepositoryLoader()
        self.chunker = CodeChunker()
        self.vector_store_manager = VectorStoreManager()
        self.reviewer = CodeReviewer()
        self.graph = self._build_graph()

    def run(
        self,
        repo_url: str,
        question: str = "Perform a general code review.",
        mode: str = "review",
    ) -> WorkflowResult:
        with timer() as total:
            state = self.graph.invoke(
                {
                    "repo_url": repo_url,
                    "question": question,
                    "mode": mode,
                    "metrics": {},
                }
            )
        metrics = dict(state.get("metrics", {}))
        metrics["total_latency_ms"] = total["latency_ms"]
        return WorkflowResult(
            summary=state["summary"],
            answer=state["answer"],
            references=state.get("references", []),
            metrics=metrics,
        )

    def _build_graph(self):
        workflow = StateGraph(ReviewState)
        workflow.add_node("load_repository", self._load_repository)
        workflow.add_node("hybrid_retrieve", self._hybrid_retrieve)
        workflow.add_node("llm_review", self._llm_review)

        workflow.set_entry_point("load_repository")
        workflow.add_edge("load_repository", "hybrid_retrieve")
        workflow.add_edge("hybrid_retrieve", "llm_review")
        workflow.add_edge("llm_review", END)
        return workflow.compile()

    def _load_repository(self, state: ReviewState) -> ReviewState:
        with timer() as load_timer:
            summary, files = self.loader.load(state["repo_url"])
            documents = self.chunker.chunk_repository(summary, files)
            cached = self.vector_store_manager.load_index(summary.full_name)
            if cached is None:
                vector_store = self.vector_store_manager.create_index(
                    summary.full_name,
                    documents,
                )
            else:
                vector_store, cached_documents = cached
                documents = cached_documents or documents

        next_state: ReviewState = {
            **state,
            "summary": summary,
            "files": files,
            "documents": documents,
            "retriever": HybridRetriever(vector_store, documents),
        }
        metrics = dict(state.get("metrics", {}))
        metrics["load_latency_ms"] = load_timer["latency_ms"]
        metrics["indexed_documents"] = len(documents)
        next_state["metrics"] = metrics
        return next_state

    def _hybrid_retrieve(self, state: ReviewState) -> ReviewState:
        result = state["retriever"].retrieve(state["question"])
        metrics = dict(state.get("metrics", {}))
        metrics["retrieval_latency_ms"] = result.latency_ms
        metrics["retrieved_documents"] = len(result.documents)
        return {
            **state,
            "retrieved_documents": result.documents,
            "references": result.references,
            "metrics": metrics,
        }

    def _llm_review(self, state: ReviewState) -> ReviewState:
        if state.get("mode") == "qa":
            answer = self.reviewer.answer_question(
                state["question"],
                state.get("retrieved_documents", []),
            )
        else:
            answer = self.reviewer.review_code(
                state["question"],
                state.get("retrieved_documents", []),
            )
        return {**state, "answer": answer}

