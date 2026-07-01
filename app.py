from __future__ import annotations

import sys
import importlib
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st


def _bootstrap_import_path() -> None:
    """Ensure package-style imports work when run from this package directory."""
    current_dir = Path(__file__).resolve().parent
    if current_dir.name == "github_ai_reviewer":
        parent_dir = str(current_dir.parent)
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)


_bootstrap_import_path()

if TYPE_CHECKING:
    from service import GitHubReviewerService


st.set_page_config(
    page_title="GitHub AI Reviewer",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def get_service() -> "GitHubReviewerService":
    try:
        from service import GitHubReviewerService
    except ModuleNotFoundError:
        GitHubReviewerService = importlib.import_module(
            "github_ai_reviewer.service"
        ).GitHubReviewerService
    return GitHubReviewerService()


def _show_references(references: list[dict]) -> None:
    if not references:
        st.info("No references were returned for this response.")
        return

    st.markdown("### References")
    for index, item in enumerate(references, start=1):
        path = item.get("path", "unknown")
        start_line = item.get("start_line", "?")
        end_line = item.get("end_line", "?")
        score = item.get("score")
        score_text = f" | score={score:.3f}" if isinstance(score, (int, float)) else ""
        st.write(f"{index}. {path}:{start_line}-{end_line}{score_text}")


def _require_repo_url(repo_url: str) -> str | None:
    normalized = repo_url.strip()
    if not normalized:
        st.error("Please enter a GitHub repository URL.")
        return None
    return normalized


def _show_analysis_summary(result: dict) -> None:
    repo = result.get("repository", {})
    st.success("Repository analyzed successfully.")
    st.json(
        {
            "full_name": repo.get("full_name"),
            "default_branch": repo.get("default_branch"),
            "file_count": repo.get("file_count"),
            "folder_count": repo.get("folder_count"),
            "indexed_file_count": result.get("indexed_file_count"),
            "languages": repo.get("languages", {}),
            "important_files": repo.get("important_files", []),
        }
    )

    source_files = result.get("source_files", [])
    with st.expander(f"Indexed source files ({len(source_files)})", expanded=False):
        st.dataframe(
            [
                {
                    "path": item.get("path"),
                    "language": item.get("language"),
                    "size": item.get("size"),
                    "download_url": item.get("download_url"),
                }
                for item in source_files
            ],
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    st.title("GitHub AI Reviewer")
    st.caption("RAG + LangGraph workflow for repository Q&A and code review")

    service = get_service()
    if "analysis_result" not in st.session_state:
        st.session_state.analysis_result = None

    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/owner/repo",
    )

    with st.sidebar:
        st.subheader("Session")
        if st.button("Reset cached service", use_container_width=True):
            get_service.clear()
            st.session_state.analysis_result = None
            st.success("Service cache cleared.")

        if st.session_state.analysis_result:
            analyzed_repo = (
                st.session_state.analysis_result.get("repository", {}).get("full_name")
            )
            st.caption(f"Last analyzed: {analyzed_repo or 'Unknown repository'}")
        else:
            st.caption("No repository analyzed yet in this session.")

    tab_analyze, tab_ask, tab_review = st.tabs(["Analyze", "Ask", "Review"])

    with tab_analyze:
        st.write("Load repository structure and source file metadata.")
        if st.button("Analyze Repository", use_container_width=True):
            normalized_repo_url = _require_repo_url(repo_url)
            if normalized_repo_url:
                with st.spinner("Analyzing repository..."):
                    try:
                        result = service.analyze_repository(normalized_repo_url)
                    except Exception as exc:
                        st.exception(exc)
                    else:
                        st.session_state.analysis_result = result
                        _show_analysis_summary(result)

        if st.session_state.analysis_result:
            _show_analysis_summary(st.session_state.analysis_result)

    with tab_ask:
        question = st.text_area(
            "Question",
            placeholder="Explain the architecture and major modules.",
            height=120,
        )
        if st.button("Ask Question", use_container_width=True):
            normalized_repo_url = _require_repo_url(repo_url)
            if not normalized_repo_url or not question.strip():
                st.error("Please provide both repository URL and a question.")
            else:
                with st.spinner("Generating answer..."):
                    try:
                        result = service.ask(normalized_repo_url, question.strip())
                    except Exception as exc:
                        st.exception(exc)
                    else:
                        st.markdown("### Answer")
                        st.write(result.get("answer", ""))
                        _show_references(result.get("references", []))
                        st.markdown("### Metrics")
                        st.json(result.get("metrics", {}))

    with tab_review:
        review_prompt = st.text_area(
            "Review Request (optional)",
            placeholder="Focus on security, architecture, and testability.",
            height=120,
        )
        if st.button("Run Code Review", use_container_width=True):
            normalized_repo_url = _require_repo_url(repo_url)
            if not normalized_repo_url:
                st.error("Please provide a repository URL.")
            else:
                with st.spinner("Reviewing repository code..."):
                    try:
                        result = service.review(normalized_repo_url, review_prompt.strip() or None)
                    except Exception as exc:
                        st.exception(exc)
                    else:
                        st.markdown("### Review")
                        st.write(result.get("review", ""))
                        _show_references(result.get("references", []))
                        st.markdown("### Metrics")
                        st.json(result.get("metrics", {}))


if __name__ == "__main__":
    main()
