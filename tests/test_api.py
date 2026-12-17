"""API contract tests: upload, polling, ask, delete, health."""

from __future__ import annotations

import dataclasses
import time

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import main
from custom_types import JobStatus
from vector_db import QdrantStorage


class FakeInngestClient:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.fail = False

    async def send(self, event):
        if self.fail:
            raise ConnectionError("dev server is down")
        self.events.append({"name": event.name, "data": event.data})
        return ["01TESTEVENT"]


@pytest.fixture
def client(monkeypatch) -> TestClient:
    store = QdrantStorage(client=QdrantClient(location=":memory:"), dim=8)
    main.app.dependency_overrides[main.get_store] = lambda: store

    fake = FakeInngestClient()
    monkeypatch.setattr(main, "get_inngest_client", lambda: fake)
    test_client = TestClient(main.app)
    test_client.fake_inngest = fake  # type: ignore[attr-defined]
    yield test_client
    main.app.dependency_overrides.clear()


def _pdf_bytes() -> bytes:
    return b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


def test_health_reports_components(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["qdrant"] == "ok"
    assert body["missing_keys"] == []


def test_upload_accepts_multiple_pdfs_and_returns_a_job_each(client: TestClient):
    response = client.post(
        "/api/documents",
        files=[
            ("files", ("one.pdf", _pdf_bytes(), "application/pdf")),
            ("files", ("two.pdf", _pdf_bytes(), "application/pdf")),
        ],
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 2
    assert {item["filename"] for item in body} == {"one.pdf", "two.pdf"}
    assert len({item["job_id"] for item in body}) == 2
    assert all(item["status"] == JobStatus.QUEUED.value for item in body)

    # one ingest event per file, each carrying its own source_id
    events = [e for e in client.fake_inngest.events if e["name"] == "rag/ingest_pdf"]
    assert len(events) == 2
    assert len({e["data"]["source_id"] for e in events}) == 2


def test_upload_rejects_non_pdf(client: TestClient):
    response = client.post(
        "/api/documents",
        files=[("files", ("evil.pdf", b"<html>hi</html>", "application/pdf"))],
    )
    assert response.status_code == 503
    assert "signature" in response.json()["detail"]


def test_upload_reports_a_dead_inngest_server_instead_of_hanging(client: TestClient):
    client.fake_inngest.fail = True
    response = client.post(
        "/api/documents", files=[("files", ("a.pdf", _pdf_bytes(), "application/pdf"))]
    )
    assert response.status_code == 503
    assert "Inngest server" in response.json()["detail"]


def test_job_polling_returns_the_worker_result(client: TestClient):
    upload = client.post(
        "/api/documents", files=[("files", ("a.pdf", _pdf_bytes(), "application/pdf"))]
    ).json()[0]

    pending = client.get(f"/api/jobs/{upload['job_id']}").json()
    assert pending["status"] == JobStatus.QUEUED.value

    main.get_job_store().set_result(
        upload["job_id"], {"ingested": 7, "num_pages": 2}, message="Indexed"
    )
    done = client.get(f"/api/jobs/{upload['job_id']}").json()
    assert done["status"] == JobStatus.COMPLETED.value
    assert done["result"]["ingested"] == 7


def test_stale_job_is_reported_as_failed(client: TestClient, monkeypatch):
    """Regression test for the endless 'Timed out waiting for run output' spinner."""
    monkeypatch.setattr(
        main, "settings", dataclasses.replace(main.settings, job_stale_after_s=0.0)
    )
    store = main.get_job_store()
    job = store.create_job(main.JobKind.QUERY)
    store.set_status(job.job_id, JobStatus.RUNNING)
    time.sleep(0.01)

    body = client.get(f"/api/jobs/{job.job_id}").json()
    assert body["status"] == JobStatus.FAILED.value
    assert "never reported a result" in body["error"]


def test_unknown_job_is_404(client: TestClient):
    assert client.get("/api/jobs/nope").status_code == 404


def test_ask_creates_a_job_and_emits_the_event(client: TestClient):
    response = client.post("/api/ask", json={"question": "What is this?", "top_k": 99})
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    event = [e for e in client.fake_inngest.events if e["name"] == "rag/query_pdf_ai"][-1]
    assert event["data"]["job_id"] == job_id
    assert event["data"]["top_k"] <= main.settings.top_k_max  # clamped


def test_ask_rejects_empty_question(client: TestClient):
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422


def test_ask_returns_503_when_inngest_is_down(client: TestClient):
    client.fake_inngest.fail = True
    response = client.post("/api/ask", json={"question": "hi"})
    assert response.status_code == 503
    assert "Inngest server" in response.json()["detail"]


def test_document_list_and_delete(client: TestClient):
    upload = client.post(
        "/api/documents", files=[("files", ("a.pdf", _pdf_bytes(), "application/pdf"))]
    ).json()[0]

    documents = client.get("/api/documents").json()
    assert any(d["source_id"] == upload["source_id"] for d in documents)

    assert client.delete(f"/api/documents/{upload['source_id']}").status_code == 200
    assert client.delete("/api/documents/missing").status_code == 404


def test_admin_reset_is_guarded_by_default(client: TestClient, monkeypatch):
    monkeypatch.delenv("ALLOW_ADMIN_RESET", raising=False)
    assert client.post("/api/admin/reset").status_code == 403


def test_ui_removes_documents_with_the_delete_verb():
    """Regression: the delete button called POST and got 405 Method Not Allowed."""
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "streamlit_app.py").read_text()
    assert 'api_delete(f"/api/documents/' in source
    assert 'api_post(f"/api/documents/{' not in source


def test_placeholder_key_is_rejected_before_a_run_starts(client: TestClient, monkeypatch):
    """A placeholder key must never reach the provider (it used to burn a run
    and surface as a bare HTTP 401)."""
    monkeypatch.setattr(
        main,
        "settings",
        dataclasses.replace(
            main.settings,
            llm_provider="deepseek",
            deepseek_api_key="your-deepseek-api-key-here",
        ),
    )
    response = client.post("/api/ask", json={"question": "hi"})
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "placeholder" in detail.lower()
    assert "DEEPSEEK_API_KEY" in detail
    assert "restart the backend" in detail
    # no event was emitted
    assert [e for e in client.fake_inngest.events if e["name"] == "rag/query_pdf_ai"] == []
