# RAG Workbench: Project Spec (v1)

> Give this file to Claude Code. Build **one block at a time**, in the order in section 9.
> After each block: run its acceptance check, commit, then stop and wait for "next".

## 1. What we are building

A configurable RAG platform. A user can:

1. Create a **Knowledge Base (KB)** by uploading PDFs and choosing an **embedder** and **chunking** settings.
2. Choose **guardrails** (toggle built-ins or add custom ones).
3. Choose or write a **system prompt** (versioned).
4. **Chat**: pick a **query-translation method**, **k**, and a **similarity threshold**; see the retrieved chunks with scores and citations, plus the answer.
5. Run **evals**: compare combinations (index x query method x k) on a question set and see a leaderboard (hit@k, MRR, latency).

Design goal: v1 is a **platform skeleton**. Future features (rerank, more vector DBs, auth/tenants, agents, faithfulness judge, re-embed jobs) must be additions, not rewrites. **Build the seams, not the future features.**

## 2. Stack

- FastAPI (API), Postgres (metadata, prompts, traces, eval results), Qdrant (vectors), Streamlit (UI), Docker Compose.
- SQLAlchemy + Alembic for Postgres.
- Reuse the existing code under `src/rag_app` (embedders, loaders, splitters, vectorstores, llms, prompts, rag). **Do not rewrite what works.** Refactor only to fit the interfaces below.

## 3. Pipeline architecture

```
INGEST: Loader -> Splitter -> Embedder -> VectorStore(Qdrant)
QUERY:  InputGuard -> QueryTransform -> Retrieve -> RetrievalGuard -> Generate -> OutputGuard
```

Every stage is a class behind a small interface, registered by name:

```python
@register("query_transform", "hyde")
class HyDE(QueryTransform):
    def run(self, query: str, ctx: Ctx) -> list[str]: ...
```

- `Ctx` carries: kb_id, index_id, session_id, trace, settings. All stage signatures take `ctx`, so future features (tenants, tools) don't change signatures.
- Registry kinds: `loader`, `splitter`, `embedder`, `query_transform`, `guard`, `generator`.
- Adding a new embedder/transform/guard = one class + one `@register` line.
- Pipelines are **built from config** (stored in Postgres), never hardcoded.

## 4. Key concepts and rules

- **KB vs Index:** a KB has documents. An **index** = one embedder + one chunking config + one Qdrant collection. A KB can have multiple indexes (needed for eval comparison).
- **Embedder is immutable per index.** Store `embedder_name` and `embedder_dim`. Queries must use the same embedder as the index. Changing embedder or chunking = create a **new index** (re-embed). Changing query transform, k, threshold, prompt, or guards is query-time only.
- **Stable chunk IDs:** `chunk_id = hash(doc_hash + chunk_idx + index_id)`. Re-uploading a changed doc replaces only that doc's chunks. Deleting a doc removes its chunks from Postgres **and** Qdrant.
- **Scores:** cosine similarity is not "confidence" and its scale differs by embedder. Label it **similarity score** in API and UI. The threshold is applied to the similarity score of the top chunk.
- **Multi-query / HyDE** produce multiple ranked lists. Merge with **Reciprocal Rank Fusion (RRF)**. The merged score is an RRF score; return each chunk's original similarity too, and which sub-query found it.
- **Trace everything:** every stage writes input, output, latency, config, prompt version to the `traces` table.
- **Version everything that affects answers:** prompts and pipeline configs have versions; messages record which versions answered.

## 5. Data model (Postgres)

- `kbs`: id, name, description, created_at
- `indexes`: id, kb_id, embedder_name, embedder_dim, chunk_size, chunk_overlap, qdrant_collection, created_at
- `documents`: id, kb_id, filename, doc_hash, status, created_at
- `chunks`: id (deterministic), document_id, index_id, page, chunk_idx, text
- `prompts`: id, kb_id (nullable for built-ins), name, version, template, is_builtin, created_at
- `guard_configs`: id, kb_id, kind, name, params (JSONB), enabled
- `sessions`: id, kb_id, created_at
- `messages`: id, session_id, role, content, citations (JSONB), prompt_version, query_settings (JSONB), created_at
- `traces`: id, message_id (nullable), kb_id, stage, input (JSONB), output (JSONB), latency_ms, meta (JSONB), created_at
- `eval_sets`: id, kb_id, name, source ("uploaded" | "synthetic"), questions (JSONB)
- `eval_runs`: id, eval_set_id, config (JSONB), hit_at_k, mrr, avg_latency_ms, created_at

Vectors live in Qdrant only (one collection per index, payload: chunk_id, document_id, page, text).

## 6. Features in detail

### 6.1 KB creation
- Upload PDFs, choose embedder (v1: `bge-small` local + one API embedder), chunk size, overlap.
- Pipeline: parse (keep page numbers) -> split -> embed -> upsert to Qdrant. Ingestion may be synchronous in v1 but must sit behind a function that can become a Celery task later.
- Vector DB is Qdrant only in v1, behind a `VectorStore` interface.

### 6.2 Guardrails
Guardrails are **checks on input or output**, not just user-written rules. Each returns `pass | block | modify` plus a `reason`, and is logged to the trace.

- **Input guards:** prompt-injection patterns, PII detection, off-topic check (query vs KB description).
- **Retrieval guard:** if top similarity score < threshold, return "not found in the documents" and skip generation.
- **Output guards:** groundedness (every claim supported by retrieved chunks), citation present.
- **Custom guards:** (a) banned keywords/regex list, (b) plain-English policy checked by an LLM (e.g. "don't give legal advice").
- Built-ins are toggles per KB. Custom ones are stored in `guard_configs`.

### 6.3 System prompt
- Pick an existing prompt or write a custom one.
- If custom: the LLM rewrites/cleans it, shows the result, and the user confirms or edits again.
- Prompts keep **fixed slots** `{context}` and `{question}` plus a **non-removable grounding and citation instruction** (prepended by the system, not editable).
- Every save creates a new version. Messages log the prompt version used.

### 6.4 Chat and search
- Inputs: question, index, query transform (`none | multi_query | hyde`), k, threshold, prompt, session.
- Response: answer (streamed via SSE) + retrieved chunks, each with similarity score, source file, page, and which sub-query found it + citations used in the answer.
- Below threshold -> "not found in the documents".
- A separate `/search` endpoint returns the retrieval results only (no generation), used by the UI results panel and by evals.

### 6.5 Evals
How it works:
1. **Question set:** user uploads JSONL (`question`, `ground_truth_chunk_ids` or `ground_truth_page`), or generate synthetic: sample chunks, LLM writes one question per chunk, that chunk is the ground truth. Label synthetic sets as "synthetic" (they are biased toward easy keyword matches).
2. **Run:** for each combo of (index x query transform x k), run retrieval for every question.
3. **Metrics:** `hit@k` (ground-truth chunk in top k), `MRR` (rank of the ground-truth chunk), and average latency. No LLM judge in v1.
4. **Leaderboard:** config, hit@k, MRR, latency, saved in `eval_runs`.
- UI wording: "On this KB with this question set, config X scored Y." Never claim general efficiency.

## 7. API (FastAPI)

- `POST /kb`, `GET /kb`, `GET /kb/{id}`
- `POST /kb/{id}/indexes`, `GET /kb/{id}/indexes`
- `POST /kb/{id}/documents` (PDF upload), `DELETE /kb/{id}/documents/{doc_id}`
- `GET/POST /kb/{id}/prompts`, `POST /kb/{id}/prompts/rewrite`
- `GET/POST/PATCH /kb/{id}/guards`
- `POST /kb/{id}/search`
- `POST /kb/{id}/chat` (SSE)
- `POST /kb/{id}/eval-sets` (upload or generate), `POST /kb/{id}/eval` (run), `GET /kb/{id}/eval/runs`
- `GET /health`

## 8. UI (Streamlit tabs)

1. **Create KB:** upload PDFs, choose embedder, chunk size, overlap.
2. **Guardrails and Prompt:** toggles, custom guards, prompt picker/editor with rewrite-confirm flow.
3. **Chat:** controls for index, query method, k, threshold. Results panel (chunks with similarity score, source, page, sub-query) + streamed answer with citations.
4. **Eval:** upload/generate question set, run, leaderboard table.

## 9. Build order (blocks)

Each block ends with an acceptance check. Do not start the next block until it passes and is committed.

**Block 0: Foundation.** Docker Compose (api, postgres, qdrant, ui), Alembic migrations for all tables, registry + interfaces, `Ctx`, `/health`.
*Check:* `docker compose up` works; migrations apply; registering a dummy stage and building it from a config dict works.

**Block 1: KB + ingestion.** `POST /kb`, indexes, PDF upload -> chunk -> embed -> Qdrant, deterministic chunk IDs, delete document, 2 embedders.
*Check:* upload a PDF, see chunks in Postgres and vectors in Qdrant; re-upload changed file replaces only its chunks; delete removes both.

**Block 2: Search.** Query transforms (`none`, `multi_query`, `hyde`) + RRF, `POST /search` with k and threshold, scores and sub-query info, trace logging.
*Check:* each transform returns results; threshold filters; traces written.

**Block 3: Chat.** Prompt storage + versioning, generation with citations, SSE streaming, sessions/messages, "not found" fallback.
*Check:* ask a question with a known answer, get a cited answer; ask an unrelated question, get "not found".

**Block 4: Guardrails.** Input (injection, PII), retrieval threshold, output (groundedness, citation), custom keyword/regex, toggles per KB, logged reasons.
*Check:* an injection attempt is blocked with a reason; a PII query is flagged; an ungrounded answer is caught.

**Block 5: Eval.** Question-set upload, synthetic generation, runner over combos, hit@k, MRR, latency, `eval_runs`, leaderboard endpoint.
*Check:* run on one KB, get a leaderboard with at least 2 indexes x 3 transforms.

**Block 6: UI.** Streamlit tabs from section 8, wired to the API.
*Check:* full flow works from the UI without curl.

**Block 7: Polish.** pytest (chunk-ID stability, RRF, each guard, metrics), README with architecture diagram, a real eval table, demo GIF, `.env.example`.

**If time runs short, cut in this order:** custom LLM-policy guard -> LLM prompt rewriting -> synthetic eval generation -> second embedder. **Never cut:** Blocks 1-3, the traces table, the eval leaderboard.

## 10. Rules for Claude Code

1. Start each block with a short plan (files to touch, interfaces involved), then implement.
2. Make the thinnest working vertical slice first, then widen.
3. No features outside the current block. Out of scope for v1: rerank, auth/tenants, Celery, extra vector DBs, agents, faithfulness judge, re-embed jobs.
4. Keep stage logic out of route handlers: routes call pipeline builders.
5. No hardcoded provider choices: embedders, transforms, and guards come from the registry and config.
6. Every block: add or update tests for what it adds, run them, commit with a clear message.
7. If a requirement here conflicts with the existing code, say so and propose the smallest change; don't silently rewrite.
8. Keep secrets in `.env`; update `.env.example` whenever new variables are added.
