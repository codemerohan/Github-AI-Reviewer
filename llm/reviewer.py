from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_groq import ChatGroq

from github_ai_reviewer.config import settings
from github_ai_reviewer.llm.prompts import CODE_REVIEW_PROMPT, REPOSITORY_QA_PROMPT


class CodeReviewer:
    """Generate grounded repository answers and code reviews with Groq."""

    def __init__(self):
        self.llm = self._build_llm()

    def answer_question(self, question: str, documents: list[Document]) -> str:
        if not documents:
            return "I could not find enough repository context to answer that question."
        if self.llm is None:
            return self._missing_key_message()
        message = (REPOSITORY_QA_PROMPT | self.llm).invoke(
            {
                "question": question,
                "context": self._format_context(documents),
            }
        )
        return self._message_text(message)

    def review_code(self, question: str, documents: list[Document]) -> str:
        if not documents:
            return "I could not find enough repository context to produce a useful code review."
        if self.llm is None:
            return self._missing_key_message()
        message = (CODE_REVIEW_PROMPT | self.llm).invoke(
            {
                "question": question or "Perform a general code review.",
                "context": self._format_context(documents),
            }
        )
        return self._message_text(message)

    def _build_llm(self) -> ChatGroq | None:
        if not settings.groq_api_key:
            return None
        return ChatGroq(
            api_key=settings.groq_api_key,
            model_name=settings.groq_model_name,
            temperature=0.15,
        )

    @staticmethod
    def _format_context(documents: list[Document]) -> str:
        sections = []
        for index, doc in enumerate(documents, start=1):
            metadata = doc.metadata or {}
            path = metadata.get("path", "unknown")
            start_line = metadata.get("start_line", "?")
            end_line = metadata.get("end_line", "?")
            sections.append(
                f"[Context {index}: {path}:{start_line}-{end_line}]\n{doc.page_content}"
            )
        return "\n\n".join(sections)

    @staticmethod
    def _message_text(message: Any) -> str:
        return str(getattr(message, "content", message)).strip()

    @staticmethod
    def _missing_key_message() -> str:
        return (
            "Repository retrieval is working, but GROQ_API_KEY is not configured. "
            "Add GROQ_API_KEY to your .env file to enable AI-generated review responses."
        )

