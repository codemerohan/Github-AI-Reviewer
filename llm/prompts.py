from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate


REPOSITORY_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior software engineer reviewing a GitHub repository. "
            "Answer only from the provided repository context. Cite files using "
            "`path:start-end` whenever possible. If context is insufficient, say what "
            "additional file or detail is needed.",
        ),
        (
            "human",
            "Question:\n{question}\n\nRepository context:\n{context}\n\n"
            "Return a clear, practical answer with file citations.",
        ),
    ]
)


CODE_REVIEW_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert AI code reviewer. Review the repository context for "
            "code quality, readability, bugs, performance, maintainability, error "
            "handling, and documentation. Be concrete and cite files using "
            "`path:start-end`. Avoid inventing code that is not shown.",
        ),
        (
            "human",
            "Review request:\n{question}\n\nRepository context:\n{context}\n\n"
            "Structure your response as: Summary, Strengths, Issues, Improvements, "
            "File References.",
        ),
    ]
)

