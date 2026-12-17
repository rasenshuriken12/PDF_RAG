"""Typed contracts shared by the Inngest steps, the API and the UI.

Everything that crosses an Inngest step boundary is a Pydantic model so the
`PydanticSerializer` can round-trip it between checkpoints.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Annotated

import pydantic
from pydantic import StringConstraints


class JobKind(str, Enum):
    INGEST = "ingest"
    QUERY = "query"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


TERMINAL_JOB_STATUSES = {JobStatus.COMPLETED, JobStatus.FAILED}


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
class Chunk(pydantic.BaseModel):
    """One embeddable slice of a page."""

    text: str
    page: int
    index: int  # position of the chunk within the page


class RAGChunkAndSrc(pydantic.BaseModel):
    """Output of the load-and-chunk step."""

    chunks: list[Chunk]
    source_id: str
    filename: str
    num_pages: int


class RAGUpsertResult(pydantic.BaseModel):
    ingested: int
    source_id: str
    filename: str
    num_pages: int


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
class SearchHit(pydantic.BaseModel):
    text: str
    source_id: str
    filename: str
    page: int
    score: float


class RAGSearchResult(pydantic.BaseModel):
    hits: list[SearchHit]


class Citation(pydantic.BaseModel):
    filename: str
    page: int
    snippet: str
    source_id: str = ""


class RAGQueryResult(pydantic.BaseModel):
    answer: str
    citations: list[Citation]
    num_contexts: int


# ---------------------------------------------------------------------------
# API-facing records
# ---------------------------------------------------------------------------
class DocumentRecord(pydantic.BaseModel):
    source_id: str
    filename: str
    status: JobStatus = JobStatus.QUEUED
    pages: int = 0
    chunks: int = 0
    error: str | None = None
    created_at: float = pydantic.Field(default_factory=time.time)
    updated_at: float = pydantic.Field(default_factory=time.time)


class JobRecord(pydantic.BaseModel):
    job_id: str
    kind: JobKind
    status: JobStatus = JobStatus.QUEUED
    message: str = ""
    error: str | None = None
    result: dict | None = None
    source_id: str | None = None
    # Inngest run id, so a failure can be traced to the exact run.
    run_id: str | None = None
    created_at: float = pydantic.Field(default_factory=time.time)
    updated_at: float = pydantic.Field(default_factory=time.time)


class UploadResponse(pydantic.BaseModel):
    source_id: str
    filename: str
    job_id: str
    status: JobStatus
    error: str | None = None


class AskRequest(pydantic.BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    top_k: int | None = None
    source_ids: list[str] | None = None


class AskResponse(pydantic.BaseModel):
    job_id: str
    status: JobStatus


class HealthResponse(pydantic.BaseModel):
    status: str
    qdrant: str
    inngest: str
    missing_keys: list[str]
    placeholder_keys: list[str] = []
    llm: str = ""
    documents: int
