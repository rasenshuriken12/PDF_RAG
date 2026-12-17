# PDF RAG App

Ask questions across **many** PDFs and get answers with **page-level citations**.
Ingestion and querying run as durable, retryable **Inngest** functions; vectors
live in **Qdrant**; embeddings come from **Gemini**.

The answer is written by a chat model, chosen by `LLM_PROVIDER`:

* `auto` (default) — **Gemini**, using the same key, if `GEMINI_API_KEY` is set
* `deepseek` — DeepSeek, if you prefer it (needs `DEEPSEEK_API_KEY`)

Both are OpenAI-compatible, so one code path drives both. **A Gemini key alone is
enough to run the whole app.**

```
Streamlit UI (8501)
   │  HTTP  (upload / ask / poll)
   ▼
FastAPI backend (8000) ── /api/inngest ──► Inngest dev server (8288)
   │                                          retries · concurrency · traces
   ├── job + document store (SQLite)   ◄── status/results written by the workers
   ├── POST /api/documents ──► event "rag/ingest_pdf"
   │      step 1  load & chunk  (page-aware, SentenceSplitter)
   │      step 2  embed (Gemini, batched) + upsert (Qdrant)
   └── POST /api/ask ────────► event "rag/query_pdf_ai"
          step 1  embed query + filtered vector search
          step 2  LLM answer (DeepSeek)
```

---

## What was broken, and what changed

| # | Problem | Root cause | Fix |
|---|---------|-----------|-----|
| 0 | **"(No answer returned)"** with a completed run | The UI read `run["output"]["answer"]` from the dev-server REST payload and fell back to `""` when the key was absent — a silent empty answer | The answer comes from the job row the worker writes; an empty result now shows the raw payload instead of a blank box. `doctor.py` isolates which stage produced nothing |
| 1 | **"Timed out waiting for run output"** — uploads/answers appeared to do nothing | The UI polled the Inngest dev server itself and only accepted the literal status `"Completed"`. Any other terminal value, or a run row that did not exist yet, fell through to a 120 s timeout with no message | The backend now owns job state (SQLite). The UI polls `GET /api/jobs/{id}`, which always returns `queued/running/completed/failed` **plus a readable error**. Jobs that stop reporting are auto-failed instead of spinning |
| 2 | Only one PDF at a time | `accept_multiple_files=False`; every upload overwrote `uploads/<name>`; no document identity | Multi-file upload; each file gets a UUID `source_id`, its own job and its own metadata. Files can never collide |
| 3 | Re-uploading a PDF silently did nothing | `RateLimit(limit=1, period=4h, key="event.data.source_id")` — the same filename could not be re-ingested for four hours | Rate limit removed. Re-ingest is **idempotent**: deterministic point ids + delete-then-upsert, so a document is replaced, not duplicated |
| 4 | Scanned/empty PDF crashed the ingest step | `chunks=[]` reached Qdrant → `ValueError: Empty update request` (reproduced) | `EmptyDocumentError` raised during parsing with an OCR hint; the job is marked failed with that message |
| 5 | Large PDFs failed to embed | Every chunk was sent in **one** `embed_content` call; Gemini caps a request at ~100 items | Batched to `EMBED_BATCH_SIZE` (100) with exponential backoff on 429/5xx |
| 6 | Citations were just filenames | Chunk payload had only `{source, text}` | Payload now carries `filename`, `page`, `chunk_index`; answers cite `[file.pdf p.N]` and the UI lists sources with page numbers |
| 7 | No way to target or remove a document | No filter, no delete | Search accepts `source_ids`; `DELETE /api/documents/{id}` removes vectors, row and file |
| 8 | Retrieval quality | No task types; queries and documents embedded identically | `RETRIEVAL_DOCUMENT` for chunks, `RETRIEVAL_QUERY` for questions |
| 9 | Worker froze under load | Blocking PDF/HTTP work ran **inside the async event loop** (verified in the SDK: sync step handlers are awaited inline) | All blocking work moved to `asyncio.to_thread` |
| 10 | Prompt injection via PDF text | Document text was concatenated into the prompt with no boundary | Excerpts are delimited inside the **user** message; the system prompt states they are untrusted data and must not be obeyed |
| 11 | Uploads trusted the client | Filename used as the path (traversal), no size/type check | `sanitize_filename` (blocks `../`, keeps Unicode names), size cap, `%PDF-` magic-byte check, page cap, UUID storage names |
| 12 | Secrets in the repo | `.env` was shipped inside the archive | `.env` is git-ignored and excluded from the deliverable; `.env.example` documents every key |
| 13 | Hardcoded dev mode | `is_production=False` | `INNGEST_IS_PRODUCTION` env var |
| 14 | No tests, no health check, no containers | — | 50 tests, `GET /health`, Dockerfiles + full compose stack |

---

## Quickstart (local, four terminals)

```bash
cp .env.example .env          # add GEMINI_API_KEY and DEEPSEEK_API_KEY
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# 1 — vector DB
docker compose up -d qdrant

# 2 — backend + worker
uvicorn main:app --reload --port 8000

# 3 — Inngest dev server (needs Node)
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery

# 4 — UI
streamlit run streamlit_app.py
```

Open <http://localhost:8501>. Ingest progress and failures appear in the UI; full
run traces are at <http://localhost:8288>.

### Everything in Docker

```bash
cp .env.example .env      # add your keys
docker compose up --build
```

---

## API

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Backend, Qdrant and Inngest status + missing keys |
| `POST` | `/api/documents` | Upload **1..N** PDFs (multipart field `files`) → one job per file |
| `GET` | `/api/documents` | List documents with pages/chunks/status |
| `DELETE` | `/api/documents/{source_id}` | Delete vectors, record and file |
| `POST` | `/api/ask` | `{question, top_k?, source_ids?}` → `{job_id}` |
| `GET` | `/api/jobs/{job_id}` | Poll: `status`, `message`, `error`, `result` |
| `POST` | `/api/admin/reset` | Drop the collection (needs `ALLOW_ADMIN_RESET=true`) |
| `POST` | `/api/inngest` | Inngest endpoint (managed by the SDK) |

```bash
curl -F "files=@a.pdf" -F "files=@b.pdf" http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/ask \
     -H 'content-type: application/json' \
     -d '{"question":"What is the notice period?","top_k":6}'
curl http://localhost:8000/api/jobs/<job_id>
```

---

## Tests

```bash
pip install pytest
pytest -q          # 50 tests, no network, no Qdrant, no API keys
ruff check .
```

Coverage highlights: page-attributed chunking, blank-page skipping, the
empty-PDF regression, filename traversal, context budgeting, citation
de-duplication, prompt-injection containment, job lifecycle and stale-job
recovery, filtered multi-document search, delete-by-document, dimension-mismatch
detection, and every HTTP endpoint.

---

## Reading a run in Inngest

There are **two** functions, and they answer different questions:

| Function | Trigger event | Steps | What its Output holds |
|----------|---------------|-------|------------------------|
| `RAG: Ingest PDF` | `rag/ingest_pdf` | `load-and-chunk`, `embed-and-upsert` | `{ingested, source_id, filename, num_pages}` |
| `RAG: Query PDF` | `rag/query_pdf_ai` | `embed-and-search`, `llm-answer` | `{answer, citations[], num_contexts}` |

An ingest run can never contain a question or an answer — it has no LLM step.
To inspect a question:

1. In the Runs list, filter **Function → `RAG: Query PDF`** (or search the event
   name `rag/query_pdf_ai`).
2. **Input** tab → `data.question`, `data.top_k`, `data.source_ids`.
3. **Trace** → `embed-and-search` shows the retrieved chunks (file + page +
   score); `llm-answer` shows the raw provider response, or the error if it failed.
4. **Output** tab → the final `answer` and `citations`.

The same information is available without the dashboard:
`GET http://localhost:8000/api/jobs/{job_id}`. Every failed job records its
Inngest `run_id`, which the UI prints with the error.

## Configuration

Every value lives in `config.py` and is read from the environment — see
`.env.example`. The ones worth knowing:

| Variable | Default | Notes |
|----------|---------|-------|
| `LLM_PROVIDER` | `auto` | `auto` \| `gemini` \| `deepseek` — which model writes answers |
| `GEMINI_CHAT_MODEL` | `gemini-2.5-flash` | Model id for answers. `doctor.py` lists what your key can use |
| `EMBED_DIM` | `3072` | Native size of `gemini-embedding-001`. Changing it requires a fresh collection |
| `EMBED_BATCH_SIZE` | `100` | Provider cap per request |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | Tokens; the model accepts 2048 tokens per text |
| `MAX_CONTEXT_CHARS` | `12000` | Retrieved text sent to the LLM |
| `MAX_UPLOAD_MB` / `MAX_PAGES` | `25` / `400` | Upload guards |
| `JOB_STALE_AFTER_S` | `240` | A silent worker is reported as failed after this |
| `QDRANT_LOCAL_PATH` | *(empty)* | Set to a directory to run Qdrant embedded — no server, no Docker |

---

## Which key do I need?

| Job | Provider | Variable |
|-----|----------|----------|
| Embeddings (turning text into vectors) | Gemini | `GEMINI_API_KEY` — **required** |
| Writing the answer | Gemini *or* DeepSeek | `GEMINI_API_KEY` (default) or `DEEPSEEK_API_KEY` |

With `LLM_PROVIDER=auto` and only a Gemini key, DeepSeek is never called. If you
see a DeepSeek error, `LLM_PROVIDER=deepseek` is set, or an old backend process
is still running — restart it and check `GET /health` → `llm`.

To see which model ids your key can actually use (model names get retired):

```bash
python -c "
import httpx, os
r = httpx.get('https://generativelanguage.googleapis.com/v1beta/openai/models',
              headers={'Authorization': 'Bearer ' + os.environ['GEMINI_API_KEY']}, timeout=20)
print(sorted(m['id'] for m in r.json()['data'])[:40])
"
```

## Troubleshooting

**Start here — run the doctor.**

```bash
python doctor.py
```

It walks config → Qdrant → embeddings → LLM → Inngest in order and prints which
link is broken, without needing Inngest at all. Two more modes:

```bash
python doctor.py --ask "what is the notice period?"   # whole chain, locally
python doctor.py --ingest some.pdf                    # chunk + embed + upsert
```

**The sidebar says "Qdrant is not running" and every document is `failed`.**
Nothing can be indexed or searched without the vector store. Start it:

```bash
docker compose up -d qdrant
# or, with no Docker, put this in .env and restart the backend:
# QDRANT_LOCAL_PATH=./qdrant_local
```

Then press **Clear N failed** in the sidebar and re-upload — the failed rows hold
no vectors, so nothing is lost. The job error now names the address it tried.

**The UI says "Could not reach the Inngest server".**
Terminal 3 is not running, or it is pointed at a different URL. Start it with
`-u http://127.0.0.1:8000/api/inngest`.

**`Missing required environment variable(s): GEMINI_API_KEY`** — the backend now
fails fast with this instead of a 401 deep inside a run. Fill in `.env`.

**`Authentication Fails, Your api key: ****here is invalid`** — DeepSeek is
masking the key it received. `****here` is the tail of
`your-deepseek-api-key-here`, so the running backend is still using the
placeholder. Three causes, in order of likelihood:

1. `.env` was not saved, or was saved to the *old* project folder.
2. `.env` was edited but the backend was not restarted — settings are read once
   at startup, and `--reload` watches `.py` files, not `.env`.
3. `DEEPSEEK_API_KEY` is exported in your shell or IDE run config. `load_dotenv`
   does not override an existing environment variable, so the stale value wins.

Check which one it is:

```bash
python -c "from config import get_settings as g; s=g(); print(s.key_status('DEEPSEEK_API_KEY'))"
```

`PLACEHOLDER (length 26)` means `.env` is not in effect; `set (length 51)` means
the process has the real key. The backend prints the same line at startup, and
`GET /health` reports `placeholder_keys`. A placeholder is now rejected with a
503 *before* an event is emitted, instead of failing inside a run.

**"No extractable text in x.pdf … run OCR"** — image-only scan. Run
`ocrmypdf in.pdf out.pdf` first.

**`Qdrant collection 'docs' stores 1536-dim vectors but EMBED_DIM is 3072`** —
left over from an earlier embedding model. Either set `EMBED_DIM=1536`, or set
`ALLOW_ADMIN_RESET=true`, call `POST /api/admin/reset`, then re-ingest.

**Answers ignore a document** — check the sidebar scope filter; empty means
"search everything".

---

## Security notes

* **Rotate any key that was ever committed or shared.** The archive you sent
  contained a `.env` with what looks like a live `GEMINI_API_KEY`; treat it as
  compromised and issue a new one.
* Uploaded PDFs are untrusted: size, extension, magic bytes and page count are
  validated, and files are stored under a generated UUID name.
* Retrieved text is treated as data, never as instructions (see `rag_utils.py`).
  This reduces prompt-injection risk; it does not eliminate it — never let the
  model trigger side effects from document content.
* `/api/admin/reset` is disabled unless `ALLOW_ADMIN_RESET=true`.
* The API has no authentication. It is meant for local/single-user use. Put it
  behind an authenticating proxy before exposing it, and set `CORS_ORIGINS` to
  your real origin instead of `*`.

## Project layout

```
config.py          validated settings (env only, no secrets in code)
custom_types.py    Pydantic contracts for steps, jobs and API
data_loader.py     validation, page-aware chunking, batched embeddings
vector_db.py       Qdrant: upsert, filtered search, delete, health
jobs.py            SQLite job + document store
rag_utils.py       context budget, citations, prompt hardening
main.py            FastAPI endpoints + Inngest functions
doctor.py          chain diagnostics + local ask/ingest (no Inngest needed)
streamlit_app.py   UI: multi-upload, document list, chat, citations
tests/             pytest suite
Dockerfile.backend Dockerfile.ui docker-compose.yml
```
