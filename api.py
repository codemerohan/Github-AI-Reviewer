from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


def _bootstrap_import_path() -> None:
	"""Ensure package-style imports work when this file is run from this folder."""
	current_dir = Path(__file__).resolve().parent
	if current_dir.name == "github_ai_reviewer":
		parent_dir = str(current_dir.parent)
		if parent_dir not in sys.path:
			sys.path.insert(0, parent_dir)


_bootstrap_import_path()

if TYPE_CHECKING:
	from service import GitHubReviewerService


def get_service() -> "GitHubReviewerService":
	try:
		from service import GitHubReviewerService
	except ModuleNotFoundError:
		GitHubReviewerService = importlib.import_module(
			"github_ai_reviewer.service"
		).GitHubReviewerService
	return GitHubReviewerService()


class AnalyzeRequest(BaseModel):
	repo_url: str = Field(..., min_length=1, description="Public GitHub repository URL")


class AskRequest(BaseModel):
	repo_url: str = Field(..., min_length=1, description="Public GitHub repository URL")
	question: str = Field(..., min_length=1, description="Question to ask about the repo")


class ReviewRequest(BaseModel):
	repo_url: str = Field(..., min_length=1, description="Public GitHub repository URL")
	question: str | None = Field(
		default=None,
		description="Optional review focus prompt",
	)


app = FastAPI(
	title="GitHub AI Reviewer API",
	description="Analyze public GitHub repos, ask questions, and generate code reviews.",
	version="1.0.0",
)


@app.get("/health")
def health() -> dict[str, str]:
	return {"status": "ok"}


@app.post("/analyze")
def analyze(payload: AnalyzeRequest) -> dict[str, Any]:
	try:
		return get_service().analyze_repository(payload.repo_url.strip())
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc
	except Exception as exc:  # pragma: no cover - defensive API guard
		raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc


@app.post("/ask")
def ask(payload: AskRequest) -> dict[str, Any]:
	try:
		return get_service().ask(payload.repo_url.strip(), payload.question.strip())
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc
	except Exception as exc:  # pragma: no cover - defensive API guard
		raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc


@app.post("/review")
def review(payload: ReviewRequest) -> dict[str, Any]:
	question = payload.question.strip() if payload.question else None
	try:
		return get_service().review(payload.repo_url.strip(), question)
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc
	except Exception as exc:  # pragma: no cover - defensive API guard
		raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc
