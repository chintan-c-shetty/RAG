# How to run RAG Workbench (and where we left off)

## 1. Needs

| What | Check |
|---|---|
| Docker + Docker Compose | `docker compose version` |
| Conda environment `rag` (Python 3.12) | `conda env list` |
| Ollama with the LLM | `ollama list` → `qwen3:4b-instruct` |

Optional: `qwen3-embedding:0.6b` in Ollama (only if a KB uses that embedder).

## 2. First time only

```bash
cd ~/Documents/Documents/RAG/rag_workbench

# Python packages
conda create -n rag python=3.12 -y          # skip if it exists
conda activate rag
pip install -r backend/requirements.txt -r frontend/requirements.txt

# LLM
ollama pull qwen3:4b-instruct

# Settings (defaults use the laptop LLM; edit to change)
cp backend/.env.example backend/.env
chmod +x run.sh
```

## 3. Every day: start

```bash
cd ~/Documents/Documents/RAG/rag_workbench
conda activate rag
./run.sh
```

`run.sh` does, in order: Docker services (Postgres, Qdrant, MinIO, Redis) → database migrations →
API → UI. Output is labelled `[api]` / `[ui]`. **Ctrl+C** stops the API and the UI (Docker keeps running).

| Open | URL |
|---|---|
| **App (UI)** | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |
| API health | http://localhost:8000/health |
| MinIO console (files) | http://localhost:9001 (ragadmin / ragadmin-dev-secret) |
| Qdrant dashboard | http://localhost:6343/dashboard |

Options:

```bash
./run.sh --reload                      # API restarts when backend code changes
./run.sh --no-services                 # Docker services already running
API_PORT=8001 UI_PORT=8502 ./run.sh    # other ports
./run.sh --help
```

Stop the Docker services (data is kept): `docker compose stop`

## 4. Using the app

1. **Sign up** (or log in).
2. **New knowledge base** → name, embedder, splitter (+ chunk size), PDF loader → *Create*.
3. On the KB page: **upload PDFs** → **Start sync** → wait for *All documents are processed*.
4. **Chat** → ask questions. Each answer shows the top 5 sources with a confidence score and
   *Open PDF at page N*. Follow-up questions ("and sick leave?") understand the conversation.

API only: import `postman/rag_workbench.postman_collection.json` into Postman
(run order is in the collection description).

## 5. Tests

```bash
cd ~/Documents/Documents/RAG/rag_workbench
pytest -q              # 140 tests; integration tests need the Docker services running
```

## 6. Using the bigger LLM on the server (gpt-oss)

In `backend/.env`:

```
RAG_LLM_URL=http://<llm-server>:11434
RAG_LLM_MODEL=gpt-oss:latest
RAG_LLM_REASONING=low
RAG_LLM_NUM_CTX=65536
RAG_LLM_MAX_OUTPUT_TOKENS=32768
RAG_LLM_TIMEOUT=1800
```

⚠ The server is reachable only over the **VPN**, and the VPN takes over Docker's address range
(172.17–172.20.x.x): with the VPN on, the API **cannot reach Postgres/Qdrant/MinIO/Redis**.
Until that is fixed (see "Next steps"), use the laptop LLM.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `port 8000 is in use` / `port 8501 is in use` | `pkill -f "uvicorn rag_workbench.api.main:app"; pkill -f "streamlit run"` |
| `/health` shows a service `"ok": false` | `docker compose up -d postgres qdrant minio redis`; check `docker compose ps` |
| Everything times out, VPN is on | Switch the VPN off (see section 6) |
| First sync of a KB is slow | The embedder downloads once (bge-small ≈ 133 MB, mpnet ≈ 418 MB) |
| A document shows *failed* | Its reason is shown under the file (e.g. scanned PDF without text) |
| Answers take 20–60 s | Normal on CPU: 2–3 LLM calls per question |
| `conda environment 'rag' not found` | `CONDA_ENV=<your env> ./run.sh` |
| Refresh in the browser logs you out | Known V1 limitation |

## 8. Where we left off (handover)

**Done (branch `rag-workbench-v1`, committed, not yet pushed):**

- Users + JWT auth.
- Catalog of embedders (bge-small, mpnet, qwen3-embedding), splitters (recursive, token, semantic),
  loaders (pymupdf, pypdf), vector DB (Qdrant), with validated settings.
- Knowledge bases: create (draft) → upload to MinIO (duplicate content rejected per KB) →
  sync (one document at a time) → settings locked.
- Retrieval: multi-query (2 extra queries) + RRF re-ranking → top 5 citations with page links.
- Conversations in Postgres; follow-ups via Redis cache (reloaded from Postgres on reopen).
- Streamlit UI for the whole flow; `run.sh`; Postman collection; `docs/models.xlsx`.

**Push the branch:**

```bash
cd ~/Documents/Documents/RAG
git push -u origin rag-workbench-v1      # then open a pull request into main on GitHub
```

**Next steps (not started):**

1. Fix the VPN / Docker clash: move the compose network to an unused range (e.g. `10.88.0.0/24`).
2. Rebuild and test the Docker images (`docker compose build`) for the new backend/frontend split.
3. Stream answers word by word (SSE) — answers currently arrive after 20–60 s.
4. Cross-encoder re-ranker and HyDE query transform (both plug into the registry).
5. Guardrails, system prompts, evals (see `docs/PROJECT_SPEC.md`).
6. UI: stay logged in after refresh; edit KB settings while draft; rename/delete KB.
7. Replace `langchain-community` PDF loaders (being discontinued).
