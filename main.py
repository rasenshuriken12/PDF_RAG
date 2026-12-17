"""FastAPI app + Inngest functions.

Flow
----
``POST /api/documents``  -> saves the PDF, creates a job + document row, emits
                            ``rag/ingest_pdf``, returns ``job_id``.
``POST /api/ask``        -> creates a job row, emits ``rag/query_pdf_ai``,
                            returns ``job_id``.
``GET  /api/jobs/{id}``  -> the single source of truth the UI polls.

The Inngest functions write their own status/result into the job store, so the
UI never has to understand Inngest's internal run states (that polling was the
cause of the "Timed out waiting for run output" error).
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import time
import uuid
from functools import lru_cache

import inngest
import inngest.fast_api
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import ConfigError, get_settings
from custom_types import (
    AskRequest,
    AskResponse,
    DocumentRecord,
    HealthResponse,
    JobKind,
    JobRecord,
    JobStatus,
    RAGChunkAndSrc,
    RAGQueryResult,
    RAGSearchResult,
    RAGUpsertResult,
    UploadResponse,
)
from data_loader import (
    EmptyDocumentError,
    PDFValidationError,
    embed_query,
    embed_texts,
    load_and_chunk_pdf,
    sanitize_filename,
    validate_pdf,
)
from jobs import JobStore
from llm import build_adapter, resolve_llm
from rag_utils import NO_ANSWER, build_context, build_messages, extract_answer
from vector_db import QdrantStorage, VectorStoreError

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
logger = logging.getLogger("rag")

settings = get_settings()


# ---------------------------------------------------------------------------
# shared singletons
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(
        app_id=settings.inngest_app_id,
        logger=logging.getLogger("uvicorn"),
        is_production=settings.inngest_is_production,
        serializer=inngest.PydanticSerializer(),
    )


@lru_cache(maxsize=1)
def get_job_store() -> JobStore:
    return JobStore(settings.db_path)


def _describe_llm() -> str:
    try:
        return resolve_llm().describe()
    except ConfigError:
        return "not configured"


_KEY_FOR_PROVIDER = {"gemini": "GEMINI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}


def _explain_llm_error(message: str, provider: str = "the provider") -> str:
    """Attach the fix to a provider error instead of leaving a bare status code."""
    lowered = message.lower()
    key_name = _KEY_FOR_PROVIDER.get(provider, "the API key")
    if "401" in message or "unauthorized" in lowered:
        return (
            message
            + f"\n\nThe {provider} API rejected the key (HTTP 401). Set a valid "
            f"{key_name} in .env and restart the backend — a placeholder value, "
            "an expired key, or a key edited after the backend started all "
            "produce exactly this. Check with `python doctor.py`."
        )
    if "402" in message or "insufficient" in lowered or "balance" in lowered:
        return message + "\n\nDeepSeek reports insufficient balance for this key."
    if "429" in message:
        return message + "\n\nDeepSeek rate-limited the request; retry shortly."
    if "404" in message:
        return (
            message
            + "\n\nThe model name was not found for this account. Run "
            "`python doctor.py` — it lists the model ids your key can actually "
            "use — then set the matching GEMINI_CHAT_MODEL / DEEPSEEK_MODEL."
        )
    return message


def _safe_error(exc: Exception) -> str:
    """Turn an exception into a message that is safe to show a user."""
    if isinstance(
        exc, (PDFValidationError, EmptyDocumentError, VectorStoreError, ConfigError)
    ):
        return str(exc)
    text = str(exc).strip() or type(exc).__name__
    return text[:400]


# ---------------------------------------------------------------------------
# Inngest: ingestion
# ---------------------------------------------------------------------------
@get_inngest_client().create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    # The old per-source "1 run / 4 hours" rate limit made re-uploading the same
    # filename a silent no-op. Concurrency + a generous throttle is enough.
    concurrency=[inngest.Concurrency(limit=settings.inngest_concurrency)],
    throttle=inngest.Throttle(limit=60, period=datetime.timedelta(minutes=1)),
    retries=2,
)
async def rag_ingest_pdf(ctx: inngest.Context) -> dict:
    data = ctx.event.data
    job_id: str = data["job_id"]
    source_id: str = data["source_id"]
    filename: str = data.get("filename", "document.pdf")
    pdf_path: str = data["pdf_path"]

    store = get_job_store()
    store.set_run_id(job_id, ctx.run_id)
    store.set_status(job_id, JobStatus.RUNNING, message="Reading the PDF")
    store.upsert_document(
        source_id=source_id, filename=filename, status=JobStatus.RUNNING
    )

    try:

        async def _load() -> RAGChunkAndSrc:
            # Blocking PDF parsing must not stall the event loop.
            return await asyncio.to_thread(load_and_chunk_pdf, pdf_path, filename)

        chunked = await ctx.step.run(
            "load-and-chunk", _load, output_type=RAGChunkAndSrc
        )
        store.set_status(
            job_id,
            JobStatus.RUNNING,
            message=f"Embedding {len(chunked.chunks)} chunks",
        )

        async def _embed_and_upsert() -> RAGUpsertResult:
            def _work() -> RAGUpsertResult:
                vectors = embed_texts([c.text for c in chunked.chunks])
                store_ = QdrantStorage()
                # Replace semantics: re-ingesting a document never duplicates it.
                store_.delete_source(chunked.source_id)
                ingested = store_.upsert_chunks(
                    source_id=chunked.source_id,
                    filename=chunked.filename,
                    chunks=chunked.chunks,
                    vectors=vectors,
                )
                return RAGUpsertResult(
                    ingested=ingested,
                    source_id=chunked.source_id,
                    filename=chunked.filename,
                    num_pages=chunked.num_pages,
                )

            return await asyncio.to_thread(_work)

        result = await ctx.step.run(
            "embed-and-upsert", _embed_and_upsert, output_type=RAGUpsertResult
        )

        store.upsert_document(
            source_id=source_id,
            filename=filename,
            status=JobStatus.COMPLETED,
            pages=result.num_pages,
            chunks=result.ingested,
        )
        store.set_result(
            job_id,
            result.model_dump(),
            message=f"Indexed {result.ingested} chunks from "
            f"{result.num_pages} page(s)",
        )
        return result.model_dump()

    except Exception as exc:  # noqa: BLE001 - recorded then re-raised for retries
        message = _safe_error(exc)
        logger.warning("Ingestion failed for %s: %s", filename, message)
        store.upsert_document(
            source_id=source_id,
            filename=filename,
            status=JobStatus.FAILED,
            error=message,
        )
        store.set_status(
            job_id, JobStatus.FAILED, message="Ingestion failed", error=message
        )
        raise


# ---------------------------------------------------------------------------
# Inngest: query
# ---------------------------------------------------------------------------
@get_inngest_client().create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai"),
    retries=2,
)
async def rag_query_pdf_ai(ctx: inngest.Context) -> dict:
    data = ctx.event.data
    job_id: str = data["job_id"]
    question: str = data["question"]
    top_k: int = int(data.get("top_k") or settings.top_k_default)
    source_ids: list[str] | None = data.get("source_ids") or None

    store = get_job_store()
    store.set_run_id(job_id, ctx.run_id)
    store.set_status(job_id, JobStatus.RUNNING, message="Searching your documents")

    stage = "search"
    try:

        async def _search() -> RAGSearchResult:
            def _work() -> RAGSearchResult:
                vector = embed_query(question)
                hits = QdrantStorage().search(
                    vector, top_k=top_k, source_ids=source_ids
                )
                return RAGSearchResult(hits=hits)

            return await asyncio.to_thread(_work)

        found = await ctx.step.run(
            "embed-and-search", _search, output_type=RAGSearchResult
        )

        context, citations = build_context(found.hits, settings.max_context_chars)
        if not context:
            result = RAGQueryResult(
                answer=NO_ANSWER, citations=[], num_contexts=0
            )
            store.set_result(job_id, result.model_dump(), message="No matching context")
            return result.model_dump()

        store.set_status(job_id, JobStatus.RUNNING, message="Writing the answer")
        stage = "answer"

        llm_config = resolve_llm()
        adapter = build_adapter(llm_config)
        raw = await ctx.step.ai.infer(
            "llm-answer",
            adapter=adapter,
            body={
                "max_tokens": settings.llm_max_tokens,
                "temperature": settings.llm_temperature,
                "messages": build_messages(question, context),
            },
        )
        answer = extract_answer(raw if isinstance(raw, dict) else dict(raw))

        result = RAGQueryResult(
            answer=answer,
            citations=citations,
            num_contexts=len(found.hits),
        )
        store.set_result(
            job_id,
            result.model_dump(),
            message=f"Answered from {len(found.hits)} chunk(s)",
        )
        return result.model_dump()

    except Exception as exc:  # noqa: BLE001
        message = _safe_error(exc)
        if stage == "answer":
            message = _explain_llm_error(
                message, settings.resolved_llm_provider() or "the provider"
            )
        logger.warning("Query failed for job %s: %s", job_id, message)
        store.set_status(job_id, JobStatus.FAILED, message="Query failed", error=message)
        raise


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------
app = FastAPI(
    title="PDF RAG API",
    version="2.0.0",
    description="Multi-document RAG over PDFs: Gemini embeddings + DeepSeek chat, "
    "orchestrated by Inngest.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ConfigError)
async def _config_error_handler(request, exc: ConfigError):  # noqa: ARG001
    """A missing key is a deployment problem, not a client error: say so plainly."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def get_store() -> QdrantStorage:
    """Dependency so tests can override it with an in-memory client."""
    return QdrantStorage()


def get_jobs() -> JobStore:
    return get_job_store()


logger.info("startup: chat model = %s", _describe_llm())
logger.info(
    "startup: GEMINI_API_KEY=%s, DEEPSEEK_API_KEY=%s, qdrant=%s, embed=%s@%s",
    settings.key_status("GEMINI_API_KEY"),
    settings.key_status("DEEPSEEK_API_KEY"),
    settings.qdrant_local_path or settings.qdrant_url,
    settings.embed_model,
    settings.embed_dim,
)


@app.get("/health", response_model=HealthResponse)
def health(store: QdrantStorage = Depends(get_store)) -> HealthResponse:
    jobs = get_job_store()
    inngest_state = "ok"
    try:
        import httpx

        base = settings.inngest_api_base.rsplit("/v1", 1)[0]
        httpx.get(base, timeout=2.0)
    except Exception as exc:  # noqa: BLE001
        inngest_state = f"unreachable ({type(exc).__name__})"

    qdrant_state = store.health()
    broken_keys = settings.missing_keys + settings.placeholder_keys
    return HealthResponse(
        status="ok" if qdrant_state == "ok" and not broken_keys else "degraded",
        qdrant=qdrant_state,
        inngest=inngest_state,
        missing_keys=settings.missing_keys,
        placeholder_keys=settings.placeholder_keys,
        llm=_describe_llm(),
        documents=len(jobs.list_documents()),
    )


@app.post("/api/documents", response_model=list[UploadResponse])
async def upload_documents(
    files: list[UploadFile] = File(..., description="One or more PDF files"),
    jobs: JobStore = Depends(get_jobs),
) -> list[UploadResponse]:
    """Accept multiple PDFs in one request; each file gets its own job."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    settings.require_keys()
    settings.ensure_dirs()

    responses: list[UploadResponse] = []
    for upload in files:
        filename = sanitize_filename(upload.filename or "document.pdf")
        source_id = uuid.uuid4().hex
        stored_path = settings.upload_dir / f"{source_id}.pdf"

        # Stream to disk with a hard size cap; never trust the client's headers.
        written = 0
        try:
            with stored_path.open("wb") as out:
                while chunk := await upload.read(1024 * 1024):
                    written += len(chunk)
                    if written > settings.max_upload_bytes:
                        raise PDFValidationError(
                            f"{filename} exceeds the "
                            f"{settings.max_upload_mb} MB limit"
                        )
                    out.write(chunk)
            validate_pdf(stored_path)
        except PDFValidationError as exc:
            stored_path.unlink(missing_ok=True)
            job = jobs.create_job(JobKind.INGEST, message="Upload rejected")
            jobs.set_status(
                job.job_id, JobStatus.FAILED, message="Upload rejected", error=str(exc)
            )
            jobs.upsert_document(
                source_id=source_id,
                filename=filename,
                status=JobStatus.FAILED,
                error=str(exc),
            )
            responses.append(
                UploadResponse(
                    source_id=source_id,
                    filename=filename,
                    job_id=job.job_id,
                    status=JobStatus.FAILED,
                    error=str(exc),
                )
            )
            continue
        finally:
            await upload.close()

        job = jobs.create_job(JobKind.INGEST, source_id=source_id, message="Queued")
        jobs.upsert_document(
            source_id=source_id, filename=filename, status=JobStatus.QUEUED
        )

        try:
            await get_inngest_client().send(
                inngest.Event(
                    name="rag/ingest_pdf",
                    data={
                        "job_id": job.job_id,
                        "source_id": source_id,
                        "filename": filename,
                        "pdf_path": str(stored_path.resolve()),
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            message = (
                "Could not reach the Inngest server. Start it with "
                "`npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest`. "
                f"({_safe_error(exc)})"
            )
            jobs.set_status(
                job.job_id, JobStatus.FAILED, message="Event not sent", error=message
            )
            jobs.upsert_document(
                source_id=source_id,
                filename=filename,
                status=JobStatus.FAILED,
                error=message,
            )
            responses.append(
                UploadResponse(
                    source_id=source_id,
                    filename=filename,
                    job_id=job.job_id,
                    status=JobStatus.FAILED,
                    error=message,
                )
            )
            continue

        responses.append(
            UploadResponse(
                source_id=source_id,
                filename=filename,
                job_id=job.job_id,
                status=JobStatus.QUEUED,
            )
        )

    if responses and all(r.status == JobStatus.FAILED for r in responses):
        raise HTTPException(
            status_code=503,
            detail=responses[0].error or "Upload failed",
        )
    return responses


@app.get("/api/documents", response_model=list[DocumentRecord])
def list_documents(jobs: JobStore = Depends(get_jobs)) -> list[DocumentRecord]:
    return jobs.list_documents()


@app.delete("/api/documents/{source_id}")
def delete_document(
    source_id: str,
    jobs: JobStore = Depends(get_jobs),
    store: QdrantStorage = Depends(get_store),
) -> dict:
    """Delete a document's vectors, its row and its file."""
    document = jobs.get_document(source_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    store.delete_source(source_id)
    (settings.upload_dir / f"{source_id}.pdf").unlink(missing_ok=True)
    jobs.delete_document(source_id)
    return {"deleted": source_id, "filename": document.filename}


@app.post("/api/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    jobs: JobStore = Depends(get_jobs),
) -> AskResponse:
    settings.require_keys()
    top_k = min(request.top_k or settings.top_k_default, settings.top_k_max)

    job = jobs.create_job(JobKind.QUERY, message="Queued")
    try:
        await get_inngest_client().send(
            inngest.Event(
                name="rag/query_pdf_ai",
                data={
                    "job_id": job.job_id,
                    "question": request.question,
                    "top_k": top_k,
                    "source_ids": request.source_ids or [],
                },
            )
        )
    except Exception as exc:  # noqa: BLE001
        message = (
            "Could not reach the Inngest server. Start it with "
            "`npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest`. "
            f"({_safe_error(exc)})"
        )
        jobs.set_status(
            job.job_id, JobStatus.FAILED, message="Event not sent", error=message
        )
        raise HTTPException(status_code=503, detail=message) from exc

    return AskResponse(job_id=job.job_id, status=JobStatus.QUEUED)


@app.get("/api/jobs/{job_id}", response_model=JobRecord)
def get_job(job_id: str, jobs: JobStore = Depends(get_jobs)) -> JobRecord:
    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # Never let a dead worker turn into an endless spinner in the UI.
    if job.status not in (JobStatus.COMPLETED, JobStatus.FAILED):
        if time.time() - job.updated_at > settings.job_stale_after_s:
            jobs.set_status(
                job.job_id,
                JobStatus.FAILED,
                message="No result reported",
                error=(
                    "The worker never reported a result within "
                    f"{int(settings.job_stale_after_s)}s. Check that the Inngest "
                    "dev server and the FastAPI worker are both running, then "
                    "look at the run in the Inngest dashboard."
                ),
            )
            job = jobs.get_job(job_id) or job
    return job


@app.post("/api/admin/reset")
def reset_collection(
    store: QdrantStorage = Depends(get_store),
    jobs: JobStore = Depends(get_jobs),
) -> dict:
    """Drop the vector collection. Guarded: set ALLOW_ADMIN_RESET=true to enable."""
    if os.getenv("ALLOW_ADMIN_RESET", "").lower() not in {"1", "true", "yes"}:
        raise HTTPException(
            status_code=403,
            detail="Set ALLOW_ADMIN_RESET=true in the environment to enable this.",
        )
    store.client.delete_collection(store.collection)
    for document in jobs.list_documents():
        jobs.delete_document(document.source_id)
    return {"reset": store.collection}


inngest.fast_api.serve(
    app,
    get_inngest_client(),
    [rag_ingest_pdf, rag_query_pdf_ai],
)
