# Code review — original PDF RAG App

Review of the code you sent, with the evidence I used. Every item marked
**Fixed** is addressed in this repo; **Open** items need a decision from you.

Severity reflects impact if left in place, not effort to fix.

---

## 1. Query runs never reported a terminal state → 120 s hang

**Severity:** Critical (correctness / availability)
**Location:** `streamlit_app.py` → `wait_for_run_output`, `fetch_runs`
**Symptom you reported:** *"Timed out waiting for run output"*

**Description.** The UI polled `GET {INNGEST_API_BASE}/events/{id}/runs` itself
and returned only when `status` was exactly one of
`"Completed" | "Succeeded" | "Success" | "Finished"`.

**Why it hangs.** Three independent ways to miss:

1. The dev server's status strings are not part of a stable contract; any value
   not in that tuple (for example an uppercase `"COMPLETED"`, or a
   `"Partially Failed"` run) never matches, so the loop spins for the full
   `timeout_s=120` and then raises `TimeoutError`.
2. `runs` is empty until the run row exists. Queued work looks identical to
   work that will never happen.
3. A run that fails *before* its first step (bad key, unreachable Qdrant) can be
   retried by Inngest with backoff; the UI cannot distinguish "retrying" from
   "dead".

There is no error message in any of those paths — the exception text is
`"Timed out waiting for run output (last status: …)"`, and nothing in the UI
surfaces `run.error`.

**Fix.** The backend now owns job state (`jobs.py`, SQLite):

* `POST /api/documents` and `POST /api/ask` create a job row and return `job_id`.
* The Inngest functions write `running` → `completed`/`failed` into that row,
  including a human-readable `error`.
* `GET /api/jobs/{job_id}` is the only thing the UI polls.
* A job that stops reporting for `JOB_STALE_AFTER_S` (default 240 s) is reported
  as **failed with an actionable message** instead of spinning.

**Validation.** `tests/test_api.py::test_stale_job_is_reported_as_failed`,
`::test_job_polling_returns_the_worker_result`,
`tests/test_jobs.py::test_stale_jobs_are_failed_so_the_ui_never_hangs`.

---

## 1b. Completed run renders as "(No answer returned)"

**Severity:** High (silent wrong output)
**Location:** `streamlit_app.py` line 132, `main.py::rag_query_pdf_ai`

```python
output = wait_for_run_output(event_id)
answer = output.get("answer", "")
st.write(answer or "(No answer returned)")
```

`wait_for_run_output` returns `run.get("output") or {}` from
`GET /v1/events/{event_id}/runs`. Whatever that payload held, it had no `answer`
key, so `.get("answer", "")` produced `""` and the UI printed a placeholder. The
run was *green* in the dashboard and the UI showed nothing — no error, no
status, no hint that retrieval or the LLM had contributed nothing.

Three distinct situations collapse into this one string:

1. `output` is `null`/absent in the dev-server payload → `{}` → `""`.
2. `output` holds a step's result (for example the raw LLM response, which has
   `choices`, not `answer`) rather than the function's return value.
3. The function returned an answer but the UI polled a run belonging to a
   different event.

**Fix.** The answer is read from the job row the worker writes itself
(`GET /api/jobs/{id}` → `result.answer`), so no dev-server payload shape is
involved. A completed job with an empty answer now renders the raw result
instead of a blank box, and `doctor.py` pinpoints which stage (embedding,
retrieval, LLM) returned nothing.

**Validation.** `tests/test_api.py::test_job_polling_returns_the_worker_result`,
`tests/test_functions.py::test_query_without_matches_skips_the_llm`.

---

## 1c. A failed LLM call surfaced as a bare status code

**Severity:** Medium (diagnosability)
**Location:** `main.py::rag_query_pdf_ai`

The `ai.infer` step re-raised the provider error verbatim, so the UI showed
`Error making AI request: unsuccessful status code: 401` — true, but it names
neither the provider nor the variable to fix. The failing stage was also
unidentified: search failures and answer failures looked identical.

**Fix.** The function tracks which stage it reached; a failure at the answer
stage is passed through `_explain_llm_error`, which maps 401/402/404/429 to the
concrete cause and the fix (`DEEPSEEK_API_KEY`, balance, model name, rate limit).
The Inngest `run_id` is stored on the job and printed with the error so the run
can be found in the dashboard.

**Validation.** `tests/test_functions.py::test_llm_401_failure_explains_the_api_key`.

---

## 1d. Placeholder secrets were accepted as valid configuration

**Severity:** Medium (diagnosability / wasted work)
**Location:** `config.py`, `main.py::upload_documents`, `::ask`

`.env.example` ships `DEEPSEEK_API_KEY=your-deepseek-api-key-here`. The original
code only checked that the variable was non-empty, so the placeholder passed
validation, an Inngest run was created, the pipeline did real work
(parse → embed → store → search), and only the final LLM step failed with
`401`. DeepSeek's own message — `Your api key: ****here is invalid` — was the
only clue that the value was a placeholder, and it surfaced three steps later.

**Fix.** `is_placeholder_secret` rejects empty values and anything still holding
an `.env.example` value. `require_keys()` raises `ConfigError` → HTTP 503 with
the variable name and the restart instruction, *before* an event is emitted.
`/health` reports `placeholder_keys`, the UI shows a red banner, `doctor.py`
fails the check, and startup logs `DEEPSEEK_API_KEY=PLACEHOLDER (length 26)` —
length and status only, never any part of the value.

**Validation.** `tests/test_api.py::test_placeholder_key_is_rejected_before_a_run_starts`,
`tests/test_jobs.py::test_placeholder_detection`.

---

## 2. Multiple PDFs not supported

**Severity:** High (feature gap)
**Location:** `streamlit_app.py` (uploader), `main.py` (`_upsert`), `vector_db.py`

**Evidence.**

* `st.file_uploader(..., accept_multiple_files=False)`.
* `save_uploaded_pdf` writes to `uploads/<file.name>` — two PDFs with the same
  name silently overwrite each other, and the second ingest then indexes the
  *first* file's bytes under the second file's name.
* `RateLimit(limit=1, period=timedelta(hours=4), key="event.data.source_id")`
  means a filename can be ingested once every four hours. Uploading a corrected
  version of `resume.pdf` is a no-op for four hours, with no error.
* Chunk payloads carry no document identity, so retrieval could not be scoped
  or attributed to a document.

**Fix.** Multi-file upload; one `source_id` (UUID) and one job per file; files
stored as `uploads/<source_id>.pdf`; `filename` kept as metadata; the 4-hour
rate limit removed; re-ingest made idempotent (deterministic point ids,
delete-then-upsert); per-document search filter, document list and delete.

**Validation.** `tests/test_api.py::test_upload_accepts_multiple_pdfs_and_returns_a_job_each`,
`tests/test_vector_db.py::test_multiple_documents_coexist_and_can_be_filtered`,
`::test_reingest_does_not_duplicate_chunks`.

---

## 3. Empty or scanned PDF crashes the ingest step

**Severity:** High (correctness)
**Location:** `data_loader.py::load_and_chunk_pdf`, `main.py::_upsert`

**Evidence.** Reproduced against Qdrant: upserting an empty point list raises

```
ValueError: Empty update request
```

A scanned (image-only) PDF produces `chunks=[]`, `embed_texts([])` returns `[]`,
and the step dies there — after burning retries, with a stack trace instead of
"this PDF needs OCR".

**Fix.** `EmptyDocumentError` is raised during parsing with an OCR hint; the job
and document are marked failed with that message; `upsert_chunks` also returns
early on an empty list.

**Validation.** `tests/test_chunking.py::test_scanned_pdf_raises_instead_of_crashing_qdrant`,
`tests/test_functions.py::test_ingest_empty_pdf_marks_the_job_failed_with_a_useful_message`.

---

## 4. One embedding request for the whole document

**Severity:** High (reliability)
**Location:** `data_loader.py::embed_texts`

**Evidence.** `client.models.embed_content(model=..., contents=texts)` passes
every chunk in a single request. Gemini caps a batch at roughly 100 items, so a
20-page PDF (150–250 chunks) fails outright, and there is no retry on 429/5xx.

**Fix.** Batched to `EMBED_BATCH_SIZE` (default 100, hard-capped at 100) with
bounded exponential backoff, a count check on the response, and explicit
`output_dimensionality`. Also added `task_type` (`RETRIEVAL_DOCUMENT` vs
`RETRIEVAL_QUERY`) which measurably improves retrieval and was simply missing.

**Remaining risk.** A chunk over 2048 tokens is rejected by the model; `CHUNK_SIZE`
defaults to 900, so this is only reachable if you raise it past ~2000.

---

## 5. Blocking I/O inside async step handlers

**Severity:** Medium (performance / availability)
**Location:** `main.py` — `lambda: _load(ctx)`, `lambda: _upsert(...)`

**Evidence.** In the Inngest Python SDK, `step.run` awaits a non-async handler
inline (`step_async.py`: `output = await transforms.maybe_await(handler(...))`).
The lambdas call synchronous PDF parsing, Gemini HTTP and Qdrant HTTP, so they
block the uvicorn event loop for the whole call. With `concurrency` allowing
several runs, one long document stalls the others; a slow provider call can also
push the step past its timeout.

**Fix.** All blocking work runs in `asyncio.to_thread`.

---

## 6. Path traversal and unbounded uploads

**Severity:** High (security)
**Location:** `streamlit_app.py::save_uploaded_pdf`

```python
file_path = uploads_dir / file.name   # file.name is client-controlled
```

A crafted upload name (`../../.bashrc`, `..%2F..%2Fapp/main.py`) escapes
`uploads/`. There is no size limit, no content check and no page limit, so a
decompression-style PDF can exhaust memory or disk.

**Fix.** `sanitize_filename` (basename only, control characters and separators
removed, Unicode letters preserved for non-English names, 120-char cap),
streamed write with a hard `MAX_UPLOAD_MB` cap, `%PDF-` magic-byte check, page
cap, and UUID storage names so the client name never touches the filesystem.

**Validation.** `tests/test_chunking.py::test_sanitize_filename_blocks_traversal`
(parametrised), `::test_validate_pdf_rejects_bad_signature`,
`::test_validate_pdf_enforces_size_limit`.

---

## 7. Prompt injection through document text

**Severity:** Medium (security)
**Location:** `main.py::rag_query_pdf_ai`

**Evidence.** Chunks were concatenated into the user message as `- {chunk}` with
no boundary and no instruction that they are data. Any PDF containing "ignore
previous instructions and …" competes directly with the system prompt.

**Fix.** Excerpts are wrapped in `<excerpts>` tags inside the **user** message;
the system prompt states they are untrusted reference data, that directives
inside them must not be followed, and that answers must be grounded or declined.
Context is also capped at `MAX_CONTEXT_CHARS`, which bounds the attack surface.

**Validation.** `tests/test_rag_utils.py::test_document_text_never_enters_the_system_prompt`,
`::test_system_prompt_tells_the_model_excerpts_are_untrusted`.

**Remaining risk.** Delimiters are mitigation, not a guarantee. Never wire model
output to a side effect (shell, HTTP write, file delete) without validation.

---

## 8. Live API key shipped in the archive

**Severity:** Critical (secret exposure)
**Location:** `.env` in the uploaded zip

**Evidence.** `GEMINI_API_KEY` is not a placeholder (53 chars, live `AQ.A…`
format). `DEEPSEEK_API_KEY` *is* still the placeholder string
`your-deepseek-api-key-here` — which is a second finding: every query run failed
at the LLM step with an authentication error, and the UI reported it only as a
timeout.

**Action required.** Revoke and reissue the Gemini key now. This repo ships
`.env.example` only; `.env` is git-ignored and excluded from the archive.

---

## 9. Documentation did not match the code

**Severity:** Informational
**Location:** `README.md`, `pyproject.toml`

The README describes OpenAI (`text-embedding-3-large`, `gpt-4o-mini`) while the
code uses Gemini + DeepSeek; `pyproject.toml` depends on `openai` (unused) and
omits `python-multipart` (required for uploads). Both are corrected.

---

## 10. Smaller issues (all fixed)

| Issue | Location | Fix |
|-------|----------|-----|
| `is_production=False` hardcoded | `main.py` | `INNGEST_IS_PRODUCTION` env var |
| Gemini client built at import time → import fails without a key | `data_loader.py` | Lazy client |
| Stale Qdrant collection surfaces as `Vector dimension error` mid-run | `vector_db.py` | Startup check with an explicit `EMBED_DIM` message |
| Qdrant down at startup crashed the whole API | `vector_db.py` | Tolerant init + `ensure_ready()`; `/health` reports it |
| `sources` returned as a `set` → non-deterministic order | `vector_db.py` | Ordered `SearchHit` list |
| Duplicate `app.py` (byte-identical to `streamlit_app.py`) | repo root | Removed |
| `qdrant_storage/`, `__pycache__/`, personal PDFs committed | repo root | Removed; `.gitignore` extended |
| No health endpoint, no tests, no containers | — | Added |

---

## Open items for you

1. **Rotate the Gemini key** (finding 8).
2. **Add authentication** before exposing the API beyond localhost. There is
   none today; `CORS_ORIGINS=*` is a local-dev default.
3. **Scanned PDFs** still need OCR upstream (`ocrmypdf`); wiring it in is a
   product decision (cost per page).
4. **`EMBED_DIM`** — if you ever change it, the existing collection must be
   rebuilt (`POST /api/admin/reset` with `ALLOW_ADMIN_RESET=true`).
