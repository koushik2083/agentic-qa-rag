# agentic-qa-rag

![Agent Evaluation CI](https://github.com/koushik2083/agentic-qa-rag/actions/workflows/ci.yml/badge.svg)

Minimal agentic RAG evaluation harness built with **LangGraph**, **ChromaDB**, **pytest**, and **GitHub Actions**.

## Architecture
- **`src/retriever.py`** — In-memory ChromaDB collection using a deterministic embedding function (`SimpleKeywordEmbedding`) for zero-API-key local and CI runs.
- **`src/agent.py`** — LangGraph `StateGraph` (`retrieve` -> conditional distance gate -> `answer` or `fallback` escalation).
- **`tests/test_agent.py`** — Parameterized `pytest` golden-dataset suite verifying both grounded retrieval and out-of-scope fallback routing.
- **`.github/workflows/ci.yml`** — Automated regression checks on every push and pull request (`python -m pytest -v`).

## Run Locally
```bash
python -m pip install -r requirements.txt
python -m pytest -v
