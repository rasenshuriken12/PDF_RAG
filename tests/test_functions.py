"""Inngest function bodies, driven by a fake context (no dev server needed)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

import main
from custom_types import (
    Chunk,
    JobStatus,
    RAGChunkAndSrc,
    SearchHit,
)
from data_loader import EmptyDocumentError
from rag_utils import NO_ANSWER

# `create_function` returns an Inngest `Function` wrapper; the callable body is
# on `_handler`. Tests exercise the body directly (no dev server involved).
INGEST = main.rag_ingest_pdf._handler
QUERY = main.rag_query_pdf_ai._handler


class FakeAI:
    def __init__(
        self, content: str = "The answer. [a.pdf p.1]", error: Exception | None = None
    ) -> None:
        self.content = content
        self.error = error
        self.calls: list[dict] = []

    async def infer(self, step_id, *, adapter, body):  # noqa: ARG002
        self.calls.append(body)
        if self.error is not None:
            raise self.error
        return {"choices": [{"message": {"content": self.content}}]}


class FakeStep:
    def __init__(self, ai: FakeAI) -> None:
        self.ai = ai
        self.ids: list[str] = []

    async def run(self, step_id, fn, output_type=None):  # noqa: ARG002
        self.ids.append(step_id)
        result = fn()
        if inspect.isawaitable(result):
            result = await result
        return result


class FakeContext:
    run_id = "01TESTRUNID"

    def __init__(self, data: dict, ai: FakeAI | None = None) -> None:
        self.event = SimpleNamespace(data=data)
        self.step = FakeStep(ai or FakeAI())


class FakeVectorStore:
    """Records what the ingestion step did."""

    instances: list[FakeVectorStore] = []

    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.upserted: dict = {}
        self.hits: list[SearchHit] = []
        FakeVectorStore.instances.append(self)

    def delete_source(self, source_id: str) -> None:
        self.deleted.append(source_id)

    def upsert_chunks(self, *, source_id, filename, chunks, vectors):  # noqa: ARG002
        self.upserted = {
            "source_id": source_id,
            "filename": filename,
            "count": len(chunks),
        }
        return len(chunks)

    def search(self, vector, top_k, source_ids=None):  # noqa: ARG002
        return self.hits


@pytest.fixture(autouse=True)
def _reset_fake_store():
    FakeVectorStore.instances.clear()


def _ingest_event(job_id: str, source_id: str = "src-1") -> dict:
    return {
        "job_id": job_id,
        "source_id": source_id,
        "filename": "notes.pdf",
        "pdf_path": "/tmp/notes.pdf",
    }


def test_ingest_happy_path_records_progress(monkeypatch):
    store = main.get_job_store()
    job = store.create_job(main.JobKind.INGEST, source_id="src-1")

    chunked = RAGChunkAndSrc(
        chunks=[Chunk(text="hello", page=1, index=0), Chunk(text="world", page=2, index=0)],
        source_id="src-1",
        filename="notes.pdf",
        num_pages=2,
    )
    monkeypatch.setattr(main, "load_and_chunk_pdf", lambda path, name: chunked)
    monkeypatch.setattr(main, "embed_texts", lambda texts: [[0.1] * 8 for _ in texts])
    monkeypatch.setattr(main, "QdrantStorage", FakeVectorStore)

    result = __import__("asyncio").run(
        INGEST(FakeContext(_ingest_event(job.job_id)))
    )

    assert result["ingested"] == 2
    assert result["num_pages"] == 2

    # re-ingest replaces rather than duplicates
    assert FakeVectorStore.instances[-1].deleted == ["src-1"]

    finished = store.get_job(job.job_id)
    assert finished.status is JobStatus.COMPLETED
    assert "Indexed 2 chunks" in finished.message

    document = store.get_document("src-1")
    assert document.status is JobStatus.COMPLETED
    assert document.chunks == 2


def test_ingest_empty_pdf_marks_the_job_failed_with_a_useful_message(monkeypatch):
    store = main.get_job_store()
    job = store.create_job(main.JobKind.INGEST, source_id="scan-1")

    def _boom(path, name):
        raise EmptyDocumentError("No extractable text in scan.pdf — run OCR")

    monkeypatch.setattr(main, "load_and_chunk_pdf", _boom)
    monkeypatch.setattr(main, "QdrantStorage", FakeVectorStore)

    with pytest.raises(EmptyDocumentError):
        __import__("asyncio").run(
            INGEST(FakeContext(_ingest_event(job.job_id, "scan-1")))
        )

    failed = store.get_job(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert "OCR" in (failed.error or "")
    assert store.get_document("scan-1").status is JobStatus.FAILED


def test_query_answers_with_citations(monkeypatch):
    store = main.get_job_store()
    job = store.create_job(main.JobKind.QUERY)

    fake_store = FakeVectorStore()
    fake_store.hits = [
        SearchHit(
            text="The deadline is 12 March.",
            source_id="src-1",
            filename="notes.pdf",
            page=3,
            score=0.82,
        )
    ]
    monkeypatch.setattr(main, "embed_query", lambda q: [0.1] * 8)
    monkeypatch.setattr(main, "QdrantStorage", lambda: fake_store)

    ai = FakeAI(content="The deadline is 12 March. [notes.pdf p.3]")
    result = __import__("asyncio").run(
        QUERY(
            FakeContext({"job_id": job.job_id, "question": "When is the deadline?"}, ai)
        )
    )

    assert result["answer"].startswith("The deadline is 12 March")
    assert result["citations"][0]["page"] == 3
    assert result["citations"][0]["filename"] == "notes.pdf"
    assert result["num_contexts"] == 1

    # the model saw a delimited, untrusted data block
    user_message = ai.calls[0]["messages"][1]["content"]
    assert "<excerpts>" in user_message

    assert store.get_job(job.job_id).status is JobStatus.COMPLETED


def test_query_without_matches_skips_the_llm(monkeypatch):
    store = main.get_job_store()
    job = store.create_job(main.JobKind.QUERY)

    fake_store = FakeVectorStore()  # no hits
    monkeypatch.setattr(main, "embed_query", lambda q: [0.1] * 8)
    monkeypatch.setattr(main, "QdrantStorage", lambda: fake_store)

    ai = FakeAI()
    result = __import__("asyncio").run(
        QUERY(
            FakeContext({"job_id": job.job_id, "question": "unrelated"}, ai)
        )
    )

    assert result["answer"] == NO_ANSWER
    assert ai.calls == []  # no wasted LLM call
    assert store.get_job(job.job_id).status is JobStatus.COMPLETED


def test_query_failure_is_recorded_on_the_job(monkeypatch):
    store = main.get_job_store()
    job = store.create_job(main.JobKind.QUERY)

    def _boom(question):
        raise RuntimeError("GEMINI_API_KEY is not set")

    monkeypatch.setattr(main, "embed_query", _boom)
    monkeypatch.setattr(main, "QdrantStorage", FakeVectorStore)

    with pytest.raises(RuntimeError):
        __import__("asyncio").run(
            QUERY(
                FakeContext({"job_id": job.job_id, "question": "hi"}, FakeAI())
            )
        )

    failed = store.get_job(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert "GEMINI_API_KEY" in (failed.error or "")


def test_llm_401_failure_explains_the_api_key(monkeypatch):
    """A bare "unsuccessful status code: 401" is not an actionable message."""
    store = main.get_job_store()
    job = store.create_job(main.JobKind.QUERY)

    fake_store = FakeVectorStore()
    fake_store.hits = [
        SearchHit(
            text="context", source_id="s", filename="a.pdf", page=1, score=0.5
        )
    ]
    monkeypatch.setattr(main, "embed_query", lambda q: [0.1] * 8)
    monkeypatch.setattr(main, "QdrantStorage", lambda: fake_store)

    ai = FakeAI(
        error=RuntimeError("Error making AI request: unsuccessful status code: 401")
    )
    with pytest.raises(RuntimeError):
        __import__("asyncio").run(
            QUERY(FakeContext({"job_id": job.job_id, "question": "hi"}, ai))
        )

    failed = store.get_job(job.job_id)
    assert failed.status is JobStatus.FAILED
    # the message names the key variable of the *resolved* provider
    assert "GEMINI_API_KEY" in (failed.error or "")
    assert "doctor.py" in (failed.error or "")
    # the run id is recorded so the failure can be traced in Inngest
    assert failed.run_id == "01TESTRUNID"
