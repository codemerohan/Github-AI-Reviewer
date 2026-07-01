# GitHub AI Reviewer

An AI-powered GitHub code reviewer built with a production-inspired architecture.

## What It Does

- Loads a public GitHub repository through the GitHub REST API.
- Extracts source files, languages, repository tree, and important files.
- Chunks code with metadata for file-level citations.
- Builds a FAISS vector index with HuggingFace embeddings.
- Runs BM25 lexical retrieval alongside dense retrieval.
- Combines both in a hybrid retriever.
- Uses LangGraph to orchestrate repository loading, retrieval, context building, and LLM review.
- Uses Groq Llama 3 through LangChain for repository Q&A and code review.
- Exposes both Streamlit and FastAPI interfaces.
- Supports LangSmith tracing through environment variables.

## Architecture

```text
GitHub Repository URL
  -> GitHubRepositoryLoader
  -> CodeChunker
  -> HuggingFace Embeddings
  -> FAISS Vector Store
  -> BM25 Retriever
  -> Hybrid Retriever
  -> LangGraph Workflow
  -> Groq CodeReviewer
  -> Streamlit / FastAPI
```

## Current Project Structure

```text
app.py
api.py
config.py
service.py
github/
  github_loader.py
  parser.py
graph/
  workflow.py
llm/
  prompts.py
  reviewer.py
rag/
  bm25.py
  chunking.py
  embeddings.py
  retrieval.py
  vector_store.py
utils/
  helpers.py
  metrics.py
requirements.txt
README.md
.env.example
LICENSE
.gitignore
```

## Prerequisites

- Python 3.10+
- Windows PowerShell

## Exact Setup and Run Procedure (Windows)

Run all commands below in this exact folder:

```powershell
cd C:\Users\HP\OneDrive\Desktop\Projects\github_ai_reviewer
```

1. Create virtual environment:

```powershell
python -m venv venv
```

2. Activate virtual environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Create `.env` in this folder (copy from `.env.example`):

```env
GITHUB_TOKEN=optional_token_for_higher_rate_limits
GROQ_API_KEY=gsk_your_key
ENABLE_LANGSMITH_TRACING=false
LANGSMITH_PROJECT=github-ai-reviewer
```

Notes:
- `GROQ_API_KEY` is required for AI-generated answers/reviews.
- Without `GROQ_API_KEY`, retrieval still runs but response text will ask for key setup.

5. Run Streamlit app:

```powershell
python -m streamlit run app.py
```

6. Open URL shown by Streamlit (typically):

```text
http://localhost:8501
```

## How to Use the App

1. Paste a public GitHub repository URL.
2. Open Analyze tab and click Analyze Repository.
3. Use Ask tab for repository Q&A.
4. Use Review tab for code review output.

## FastAPI Status

FastAPI backend is implemented.

Start API server with:

```powershell
python -m uvicorn api:app --reload
```

Open docs at:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

- `GET /health`
- `POST /analyze`
- `POST /ask`
- `POST /review`

Example request body:

```json
{
  "repo_url": "https://github.com/owner/repo",
  "question": "Explain this repository architecture."
}
```

Quick test with PowerShell:

```powershell
Invoke-RestMethod -Method Get -Uri http://127.0.0.1:8000/health
```

```powershell
$body = @{
  repo_url = "https://github.com/owner/repo"
  question = "Explain repository architecture"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" -Body $body
```

## Optional: Run from Parent Folder

If you are in `C:\Users\HP\OneDrive\Desktop\Projects`:

```powershell
python -m streamlit run github_ai_reviewer/app.py
```

## Troubleshooting

- If activation is blocked, re-run:
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`
- If you see 401 Unauthorized on a public repo, your `GITHUB_TOKEN` is likely invalid or expired. Update it or remove it from `.env`.
- If GitHub API returns 403, set `GITHUB_TOKEN` in `.env`.
- If responses mention missing key, verify `GROQ_API_KEY` then restart Streamlit.

