from __future__ import annotations

from dataclasses import asdict
from typing import Any

from github_ai_reviewer.github.github_loader import GitHubRepositoryLoader
from github_ai_reviewer.graph.workflow import RepositoryReviewWorkflow


class GitHubReviewerService:
    """Application service used by API and Streamlit."""

    def __init__(self):
        self.loader = GitHubRepositoryLoader()
        self.workflow = RepositoryReviewWorkflow()

    def analyze_repository(self, repo_url: str) -> dict[str, Any]:
        summary, files = self.loader.load(repo_url)
        return {
            "repository": asdict(summary),
            "indexed_file_count": len(files),
            "source_files": [
                {
                    "path": file.path,
                    "language": file.language,
                    "size": file.size,
                    "download_url": file.download_url,
                }
                for file in files
            ],
        }

    def ask(self, repo_url: str, question: str) -> dict[str, Any]:
        result = self.workflow.run(repo_url, question=question, mode="qa")
        return {
            "repository": asdict(result.summary),
            "answer": result.answer,
            "references": result.references,
            "metrics": result.metrics,
        }

    def review(self, repo_url: str, question: str | None = None) -> dict[str, Any]:
        result = self.workflow.run(
            repo_url,
            question=question or "Perform a general code review.",
            mode="review",
        )
        return {
            "repository": asdict(result.summary),
            "review": result.answer,
            "references": result.references,
            "metrics": result.metrics,
        }

