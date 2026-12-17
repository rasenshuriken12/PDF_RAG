"""Streamlit front-end for the PDF RAG app.

Everything goes through the FastAPI backend (``API_BASE_URL``), never directly
to Inngest. That is deliberate: the old version polled the Inngest dev server
itself and waited for the literal string "Completed", which is why uploads and
questions appeared to do nothing until a 120 s timeout.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
POLL_TIMEOUT_S = float(os.getenv("UI_POLL_TIMEOUT_S", "180"))
POLL_INTERVAL_S = 0.6

st.set_page_config(page_title="PDF RAG", page_icon="📄", layout="wide")


# ---------------------------------------------------------------------------
# backend helpers
# ---------------------------------------------------------------------------
def api_get(path: str, **kwargs: Any) -> Any:
    response = requests.get(f"{API_BASE}{path}", timeout=15, **kwargs)
    response.raise_for_status()
    return response.json()


def api_post(path: str, **kwargs: Any) -> Any:
    response = requests.post(f"{API_BASE}{path}", timeout=120, **kwargs)
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(detail)
    return response.json()


def api_delete(path: str) -> Any:
    response = requests.delete(f"{API_BASE}{path}", timeout=30)
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text)
        raise RuntimeError(detail)
    return response.json()


def wait_for_job(job_id: str, timeout: float = POLL_TIMEOUT_S) -> dict:
    """Poll the backend until the job is terminal, or fail with the real reason."""
    deadline = time.time() + timeout
    last = "queued"
    while time.time() < deadline:
        job = api_get(f"/api/jobs/{job_id}")
        last = job.get("status", last)
        if last == "completed":
            return job
        if last == "failed":
            detail = job.get("error") or "The job failed"
            if job.get("run_id"):
                detail += (
                    f"\n\nInngest run id: `{job['run_id']}` "
                    "(dashboard → Runs → search this id to see every step)."
                )
            raise RuntimeError(detail)
        time.sleep(POLL_INTERVAL_S)
    raise RuntimeError(
        f"Gave up after {int(timeout)}s (last status: {last}). "
        "Open http://localhost:8288 to inspect the run."
    )


# ---------------------------------------------------------------------------
# sidebar: health + documents
# ---------------------------------------------------------------------------
def render_sidebar() -> list[str]:
    st.sidebar.title("Knowledge base")

    try:
        health = api_get("/health")
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Backend unreachable at {API_BASE}\n\n{exc}")
        return []

    badge = "🟢" if health["status"] == "ok" else "🟠"
    st.sidebar.markdown(f"{badge} **Backend:** {health['status']}")

    qdrant_ok = health["qdrant"] == "ok"
    if qdrant_ok:
        st.sidebar.caption(f"Qdrant: ok · Inngest: {health['inngest']}")
    else:
        st.sidebar.error("**Qdrant is not running.** Nothing can be indexed or "
                         "searched until it is.")
        st.sidebar.code("docker compose up -d qdrant", language="bash")
        st.sidebar.caption(
            "No Docker? Put `QDRANT_LOCAL_PATH=./qdrant_local` in `.env`, "
            "restart the backend, and Qdrant runs embedded."
        )
        with st.sidebar.expander("Full error"):
            st.write(health["qdrant"])

    if health["missing_keys"]:
        st.sidebar.warning("Missing keys: " + ", ".join(health["missing_keys"]))
    if health.get("placeholder_keys"):
        st.sidebar.error(
            "Placeholder keys still in use: "
            + ", ".join(health["placeholder_keys"])
            + ". Put the real key in `.env` and **restart the backend**."
        )

    try:
        documents = api_get("/api/documents")
    except Exception:  # noqa: BLE001
        documents = []

    st.sidebar.subheader(f"Documents ({len(documents)})")
    failed = [d for d in documents if d["status"] == "failed"]
    if failed:
        if st.sidebar.button(f"Clear {len(failed)} failed"):
            for doc in failed:
                try:
                    api_delete(f"/api/documents/{doc['source_id']}")
                except Exception:  # noqa: BLE001 - already gone is fine
                    pass
            st.rerun()
    if not documents:
        st.sidebar.caption("Nothing ingested yet.")

    for doc in documents:
        icon = {"completed": "✅", "failed": "❌", "running": "⏳"}.get(
            doc["status"], "⏳"
        )
        columns = st.sidebar.columns([5, 1])
        label = f"{icon} {doc['filename']}"
        if doc["status"] == "completed":
            detail = f"{doc['pages']} pages · {doc['chunks']} chunks"
        elif doc["status"] == "failed" and doc.get("error"):
            detail = doc["error"][:160]
        else:
            detail = doc["status"]
        columns[0].markdown(
            f"**{label}**  \n<small>{detail}</small>", unsafe_allow_html=True
        )
        if columns[1].button("✕", key=f"del-{doc['source_id']}", help="Delete document"):
            try:
                api_delete(f"/api/documents/{doc['source_id']}")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.sidebar.error(f"Delete failed: {exc}")

    if documents:
        st.sidebar.divider()
        st.sidebar.caption("Search scope")
        choices = {
            f"{d['filename']}": d["source_id"]
            for d in documents
            if d["status"] == "completed"
        }
        selected = st.sidebar.multiselect(
            "Limit answers to",
            options=list(choices),
            default=[],
            help="Leave empty to search every document.",
        )
        return [choices[name] for name in selected]
    return []


# ---------------------------------------------------------------------------
# upload
# ---------------------------------------------------------------------------
def render_upload() -> None:
    st.subheader("1. Add PDFs")
    uploads = st.file_uploader(
        "Drop one or more PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Scanned image-only PDFs need OCR first.",
    )

    if uploads and st.button(f"Ingest {len(uploads)} file(s)", type="primary"):
        files = [
            ("files", (upload.name, upload.getvalue(), "application/pdf"))
            for upload in uploads
        ]
        try:
            results = api_post("/api/documents", files=files)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Upload failed: {exc}")
            return

        progress = st.progress(0.0)
        for position, result in enumerate(results, start=1):
            try:
                if result["status"] == "failed":
                    raise RuntimeError(result.get("error") or "rejected")
                job = wait_for_job(result["job_id"])
                payload = job.get("result") or {}
                st.success(
                    f"{result['filename']} — indexed {payload.get('ingested', 0)} "
                    f"chunks from {payload.get('num_pages', 0)} page(s)"
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"{result['filename']} — {exc}")
            progress.progress(position / len(results))
        progress.empty()
        st.rerun()


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------
def render_chat(source_ids: list[str]) -> None:
    st.subheader("2. Ask questions")
    st.session_state.setdefault("messages", [])

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("citations"):
                render_citations(message["citations"])

    question = st.chat_input("Ask something about your PDFs…")
    if not question:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and writing…"):
            try:
                job_id = api_post(
                    "/api/ask",
                    json={
                        "question": question,
                        "top_k": st.session_state.get("top_k", 6),
                        "source_ids": source_ids or None,
                    },
                )["job_id"]
                job = wait_for_job(job_id)
                payload = job.get("result") or {}
                answer = payload.get("answer") or ""
                if not answer:
                    # Never show a blank box: surface what the worker returned.
                    answer = (
                        "**The job completed but returned no answer.** "
                        "Raw result:\n```json\n"
                        + json.dumps(payload)[:800]
                        + "\n```"
                    )
                citations = payload.get("citations", [])
            except Exception as exc:  # noqa: BLE001
                answer = f"**Something went wrong.** {exc}"
                citations = []

        st.markdown(answer)
        if citations:
            render_citations(citations)

    st.session_state["messages"].append(
        {"role": "assistant", "content": answer, "citations": citations}
    )


def render_citations(citations: list[dict]) -> None:
    with st.expander(f"Sources ({len(citations)})", expanded=False):
        for index, citation in enumerate(citations, start=1):
            st.markdown(
                f"**{index}. {citation['filename']} — page {citation['page']}**"
            )
            snippet = citation["snippet"]
            st.caption(snippet + ("…" if len(snippet) >= 240 else ""))


def render_settings() -> None:
    st.session_state.setdefault("top_k", 6)
    with st.sidebar.expander("Retrieval settings"):
        st.session_state["top_k"] = st.slider(
            "Chunks to retrieve", 1, 20, st.session_state["top_k"]
        )
        if st.button("Clear chat"):
            st.session_state["messages"] = []
            st.rerun()


def main() -> None:
    st.title("📄 PDF RAG")
    st.caption("Gemini embeddings · DeepSeek answers · Inngest orchestration · Qdrant")

    source_ids = render_sidebar()
    render_settings()
    render_upload()
    st.divider()
    render_chat(source_ids)


main()
