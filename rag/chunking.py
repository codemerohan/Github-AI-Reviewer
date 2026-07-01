from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from github_ai_reviewer.config import settings
from github_ai_reviewer.github.parser import RepositoryFile, RepositorySummary


CODE_SEPARATORS = [
    "\nclass ",
    "\ndef ",
    "\nfunction ",
    "\nexport ",
    "\nconst ",
    "\nlet ",
    "\nvar ",
    "\n# ",
    "\n## ",
    "\n\n",
    "\n",
    " ",
    "",
]


class CodeChunker:
    """Split repository files into retrieval-friendly LangChain documents."""

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size or settings.chunk_size,
            chunk_overlap=chunk_overlap or settings.chunk_overlap,
            separators=CODE_SEPARATORS,
        )

    def chunk_repository(
        self,
        summary: RepositorySummary,
        files: list[RepositoryFile],
    ) -> list[Document]:
        documents: list[Document] = []
        global_chunk_id = 1

        for file in files:
            chunks = self.splitter.split_text(file.content)
            search_offset = 0

            for local_index, chunk in enumerate(chunks, start=1):
                start_line, end_line, search_offset = self._line_range(
                    file.content,
                    chunk,
                    search_offset,
                )
                documents.append(
                    Document(
                        page_content=self._format_chunk_text(file, chunk),
                        metadata={
                            "repo": summary.full_name,
                            "repo_url": summary.html_url,
                            "path": file.path,
                            "language": file.language,
                            "chunk_id": global_chunk_id,
                            "file_chunk_index": local_index,
                            "start_line": start_line,
                            "end_line": end_line,
                            "sha": file.sha,
                            "download_url": file.download_url,
                            "source": f"{summary.html_url}/blob/{summary.default_branch}/{file.path}",
                        },
                    )
                )
                global_chunk_id += 1

        return documents

    @staticmethod
    def _format_chunk_text(file: RepositoryFile, chunk: str) -> str:
        return f"File: {file.path}\nLanguage: {file.language}\n\n{chunk.strip()}"

    @staticmethod
    def _line_range(content: str, chunk: str, search_offset: int) -> tuple[int, int, int]:
        start = content.find(chunk, search_offset)
        if start == -1:
            start = content.find(chunk)
        if start == -1:
            return 1, max(chunk.count("\n") + 1, 1), search_offset

        end = start + len(chunk)
        start_line = content.count("\n", 0, start) + 1
        end_line = content.count("\n", 0, end) + 1
        return start_line, end_line, end

