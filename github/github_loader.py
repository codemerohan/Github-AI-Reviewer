from __future__ import annotations

import base64
from typing import Any
from urllib.parse import quote

import requests

from github_ai_reviewer.config import settings
from github_ai_reviewer.github.parser import (
    RepositoryFile,
    RepositorySummary,
    build_repository_tree,
    choose_important_files,
    detect_language,
    parse_github_url,
    should_include_path,
)


class GitHubRepositoryLoader:
    """Load public GitHub repositories through the GitHub REST API."""

    api_base_url = "https://api.github.com"

    def __init__(self, token: str | None = None):
        self.token = token or settings.github_token

    def load(self, repo_url: str) -> tuple[RepositorySummary, list[RepositoryFile]]:
        repo_ref = parse_github_url(repo_url)
        repo_payload = self._request_json(f"/repos/{repo_ref.full_name}")
        branch = repo_ref.branch or repo_payload["default_branch"]

        tree_payload = self._request_json(
            f"/repos/{repo_ref.full_name}/git/trees/{quote(branch, safe='')}",
            params={"recursive": "1"},
        )
        tree_items = tree_payload.get("tree", [])
        candidate_items = [
            item
            for item in tree_items
            if item.get("type") == "blob"
            and should_include_path(
                item.get("path", ""),
                int(item.get("size") or 0),
                settings.max_file_size_bytes,
            )
        ]

        files = [
            self._load_file(repo_ref.full_name, item)
            for item in candidate_items
        ]
        languages = self._request_json(f"/repos/{repo_ref.full_name}/languages")
        all_paths = [item.get("path", "") for item in tree_items if item.get("type") == "blob"]
        folders = {
            "/".join(path.split("/")[:-1])
            for path in all_paths
            if "/" in path
        }

        summary = RepositorySummary(
            name=repo_payload["name"],
            full_name=repo_payload["full_name"],
            default_branch=repo_payload["default_branch"],
            description=repo_payload.get("description"),
            html_url=repo_payload["html_url"],
            languages=languages,
            file_count=len(all_paths),
            folder_count=len(folders),
            tree=build_repository_tree(all_paths),
            important_files=choose_important_files(all_paths),
        )
        return summary, files

    def _load_file(self, full_name: str, item: dict[str, Any]) -> RepositoryFile:
        path = item["path"]
        file_payload = self._request_json(f"/repos/{full_name}/contents/{path}")
        raw_content = file_payload.get("content", "")
        encoding = file_payload.get("encoding")
        if encoding != "base64":
            content = ""
        else:
            content = base64.b64decode(raw_content).decode("utf-8", errors="replace")

        return RepositoryFile(
            path=path,
            content=content,
            size=int(file_payload.get("size") or item.get("size") or 0),
            sha=file_payload.get("sha"),
            download_url=file_payload.get("download_url"),
            language=detect_language(path),
            metadata={
                "source": "github",
                "path": path,
                "sha": file_payload.get("sha"),
                "download_url": file_payload.get("download_url"),
            },
        )

    def _request_json(
        self,
        path: str,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        def _make_headers(use_token: bool) -> dict[str, str]:
            request_headers = {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
            if use_token and self.token:
                request_headers["Authorization"] = f"Bearer {self.token}"
            return request_headers

        response = requests.get(
            f"{self.api_base_url}{path}",
            headers=_make_headers(use_token=True),
            params=params,
            timeout=settings.request_timeout_seconds,
        )

        # Invalid or expired token should not block access to public repositories.
        if response.status_code == 401 and self.token:
            response = requests.get(
                f"{self.api_base_url}{path}",
                headers=_make_headers(use_token=False),
                params=params,
                timeout=settings.request_timeout_seconds,
            )

        if response.status_code == 401:
            raise ValueError(
                "GitHub authentication failed (401 Unauthorized). "
                "Update or remove GITHUB_TOKEN in .env, then retry."
            )
        if response.status_code == 404:
            raise ValueError("Repository or branch was not found. Check that the repo is public.")
        if response.status_code == 403:
            raise ValueError("GitHub API rate limit reached. Add GITHUB_TOKEN to your .env file.")
        response.raise_for_status()
        return response.json()
