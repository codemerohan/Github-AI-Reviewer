from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from urllib.parse import urlparse


SOURCE_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".cs",
    ".php",
    ".rb",
    ".swift",
    ".kt",
    ".kts",
    ".scala",
    ".sql",
    ".html",
    ".css",
    ".scss",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".ini",
    ".cfg",
}

IGNORED_DIRECTORIES = {
    ".git",
    ".github",
    ".idea",
    ".vscode",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".venv",
    "venv",
    "env",
    ".mypy_cache",
    ".pytest_cache",
}

LANGUAGE_BY_EXTENSION = {
    ".py": "Python",
    ".js": "JavaScript",
    ".jsx": "JavaScript",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".java": "Java",
    ".go": "Go",
    ".rs": "Rust",
    ".cpp": "C++",
    ".c": "C",
    ".h": "C/C++ Header",
    ".hpp": "C++ Header",
    ".cs": "C#",
    ".php": "PHP",
    ".rb": "Ruby",
    ".swift": "Swift",
    ".kt": "Kotlin",
    ".kts": "Kotlin",
    ".scala": "Scala",
    ".sql": "SQL",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".md": "Markdown",
    ".toml": "TOML",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".json": "JSON",
}


@dataclass(frozen=True)
class GitHubRepoRef:
    owner: str
    repo: str
    branch: str | None = None

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


@dataclass(frozen=True)
class RepositoryFile:
    path: str
    content: str
    size: int
    sha: str | None = None
    download_url: str | None = None
    language: str = "Unknown"
    metadata: dict[str, str | int | None] = field(default_factory=dict)


@dataclass(frozen=True)
class RepositorySummary:
    name: str
    full_name: str
    default_branch: str
    description: str | None
    html_url: str
    languages: dict[str, int]
    file_count: int
    folder_count: int
    tree: str
    important_files: list[str]


def parse_github_url(url: str) -> GitHubRepoRef:
    """Parse a public GitHub repository URL into owner/repo/optional branch."""
    parsed = urlparse(url.strip())
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        raise ValueError("Please provide a valid github.com repository URL.")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include an owner and repository name.")

    owner, repo = parts[0], re.sub(r"\.git$", "", parts[1])
    branch = None
    if len(parts) >= 4 and parts[2] == "tree":
        branch = "/".join(parts[3:])

    return GitHubRepoRef(owner=owner, repo=repo, branch=branch)


def should_include_path(path: str, size: int, max_file_size_bytes: int) -> bool:
    """Return True when a repository path is suitable for review indexing."""
    pure_path = PurePosixPath(path)
    if any(part in IGNORED_DIRECTORIES for part in pure_path.parts):
        return False
    if size > max_file_size_bytes:
        return False
    return pure_path.suffix.lower() in SOURCE_EXTENSIONS


def detect_language(path: str) -> str:
    return LANGUAGE_BY_EXTENSION.get(PurePosixPath(path).suffix.lower(), "Unknown")


def build_repository_tree(paths: list[str], max_entries: int = 250) -> str:
    """Build a compact text tree from repository file paths."""
    lines: list[str] = []
    for path in sorted(paths)[:max_entries]:
        depth = max(len(PurePosixPath(path).parts) - 1, 0)
        lines.append(f"{'  ' * depth}- {PurePosixPath(path).name}")
    if len(paths) > max_entries:
        lines.append(f"... {len(paths) - max_entries} more files")
    return "\n".join(lines)


def choose_important_files(paths: list[str], limit: int = 12) -> list[str]:
    """Pick files that usually explain architecture, setup, and runtime behavior."""
    priority_patterns = (
        "readme",
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "main.",
        "app.",
        "api.",
        "server.",
        "routes",
        "config",
        "settings",
        "auth",
        "models",
        "schema",
        "database",
    )

    def score(path: str) -> tuple[int, str]:
        lowered = path.lower()
        priority = next(
            (index for index, pattern in enumerate(priority_patterns) if pattern in lowered),
            len(priority_patterns),
        )
        depth = len(PurePosixPath(path).parts)
        return priority + depth, path

    return sorted(paths, key=score)[:limit]

