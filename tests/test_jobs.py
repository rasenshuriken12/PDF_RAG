"""Job store: lifecycle, stale-job recovery, document bookkeeping."""

from __future__ import annotations

import time
from pathlib import Path

from custom_types import JobKind, JobStatus
from jobs import JobStore


def _store(tmp_dir: Path) -> JobStore:
    return JobStore(tmp_dir / "jobs.db")


def test_job_lifecycle(tmp_dir: Path):
    store = _store(tmp_dir)
    job = store.create_job(JobKind.QUERY, message="Queued")
    assert job.status is JobStatus.QUEUED

    store.set_status(job.job_id, JobStatus.RUNNING, message="Searching")
    assert store.get_job(job.job_id).status is JobStatus.RUNNING

    store.set_result(job.job_id, {"answer": "42"}, message="Done")
    finished = store.get_job(job.job_id)
    assert finished.status is JobStatus.COMPLETED
    assert finished.result == {"answer": "42"}
    assert finished.error is None


def test_failure_records_a_readable_error(tmp_dir: Path):
    store = _store(tmp_dir)
    job = store.create_job(JobKind.INGEST)
    store.set_status(
        job.job_id, JobStatus.FAILED, message="Ingestion failed", error="No text"
    )
    stored = store.get_job(job.job_id)
    assert stored.status is JobStatus.FAILED
    assert stored.error == "No text"


def test_stale_jobs_are_failed_so_the_ui_never_hangs(tmp_dir: Path):
    """This is the regression test for the 120 s 'Timed out' spinner."""
    store = _store(tmp_dir)
    job = store.create_job(JobKind.QUERY)
    store.set_status(job.job_id, JobStatus.RUNNING)

    assert store.purge_stale_jobs(older_than_s=3600) == 0

    time.sleep(0.01)
    assert store.purge_stale_jobs(older_than_s=0.001) == 1
    recovered = store.get_job(job.job_id)
    assert recovered.status is JobStatus.FAILED
    assert "never reported a result" in (recovered.error or "")


def test_documents_are_listed_updated_and_deleted(tmp_dir: Path):
    store = _store(tmp_dir)
    store.upsert_document(
        source_id="abc", filename="a.pdf", status=JobStatus.QUEUED
    )
    store.upsert_document(
        source_id="abc",
        filename="a.pdf",
        status=JobStatus.COMPLETED,
        pages=3,
        chunks=12,
    )
    documents = store.list_documents()
    assert len(documents) == 1
    assert documents[0].chunks == 12 and documents[0].pages == 3

    assert store.delete_document("abc") is True
    assert store.list_documents() == []
    assert store.delete_document("abc") is False


def test_unknown_job_returns_none(tmp_dir: Path):
    assert _store(tmp_dir).get_job("does-not-exist") is None


def test_placeholder_detection():
    from config import is_placeholder_secret

    assert is_placeholder_secret("") is True
    assert is_placeholder_secret("your-deepseek-api-key-here") is True
    assert is_placeholder_secret("sk-1234567890abcdef") is False
