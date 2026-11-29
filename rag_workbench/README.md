# RAG Workbench

Create knowledge bases from PDFs, choose how they are chunked and embedded, and chat with
them. Answers cite their sources with a confidence score and a link to the exact PDF page.

```
Login -> Create KB (embedder, splitter, loader) -> Upload PDFs -> Sync -> Chat with citations
```

## Features

- **Users**: sign up, log in (JWT), edit profile.
- **Knowledge bases**: choose an embedder, splitter (recursive, token, semantic) and PDF loader from
  a catalog of valid options; settings are validated (e.g. chunk size must fit the embedder) and
  locked after the first sync.
- **Documents**: stored in MinIO; duplicate content in a KB is rejected; delete any time.
- **Sync**: chunk -> embed -> store in Qdrant, one document at a time, with progress.
- **Retrieval**: multi-query (the LLM writes extra queries) + Reciprocal Rank Fusion -> top 5.
- **Conversations**: follow-up questions understood from recent turns (Redis cache, reloaded from
  Postgres when a conversation is reopened); every message is saved.
- **UI**: Streamlit, talks to the API only.

## Layout

```
backend/    FastAPI app, SQLAlchemy models, Alembic migrations, tests   (src/rag_workbench)
frontend/   Streamlit UI                                               (app.py, rag_ui/, views/)
docs/       PROJECT_SPEC.md, models.xlsx (models in use: size, context, trade-offs)
postman/    API collection with example requests
run.sh      starts services + API + UI
```

## Run it

Full guide, troubleshooting and where we left off: **[HOW_TO_RUN.md](HOW_TO_RUN.md)**.

Needs Docker, conda (environment `rag`) and Ollama.

```bash
conda create -n rag python=3.12 -y && conda activate rag
pip install -r backend/requirements.txt -r frontend/requirements.txt

cp backend/.env.example backend/.env    # choose the LLM etc.
./run.sh                                # services + migrations + API + UI
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs
- `./run.sh --reload` restarts the API on code changes; `./run.sh --help` for options.

### LLM

By default the LLM is `qwen3:4b-instruct` on the local Ollama (`ollama pull qwen3:4b-instruct`).
To use another Ollama server or model, set `RAG_LLM_*` in `backend/.env` (examples in
`backend/.env.example`).

## Tests

```bash
pytest -q        # from this folder or backend/; integration tests need ./run.sh services running
```

## Services (docker compose)

| Service | Port | Used for |
|---|---|---|
| Postgres | 5432 | users, KBs, documents, chunks, conversations |
| Qdrant | 6343 | vectors (one collection per KB) |
| MinIO | 9000 / 9001 (console) | uploaded files, citation links |
| Redis | 6380 | recent conversation turns (cache) |
