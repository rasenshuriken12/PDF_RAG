#!/usr/bin/env python3
"""doctor.py — diagnose the RAG stack *without* Inngest in the loop.

When the UI says "no answer", the question is always one of four things:

    config -> embeddings -> vector store -> LLM

This script walks that chain in order and tells you which link is broken, using
the same modules the app uses. It never prints a secret.

    python doctor.py                      # check everything
    python doctor.py --ask "your question" # run the full chain locally
    python doctor.py --ingest some.pdf     # chunk + embed + upsert one file
"""

from __future__ import annotations

import argparse
import sys

import httpx

from config import ConfigError, get_settings, is_placeholder_secret
from data_loader import embed_query, embed_texts, load_and_chunk_pdf
from llm import LLMConfig, resolve_llm
from rag_utils import NO_ANSWER, build_context, build_messages, extract_answer
from vector_db import QdrantStorage, VectorStoreError

PASS, FAIL, WARN, INFO = "PASS", "FAIL", "WARN", "INFO"
_ICON = {PASS: "✓", FAIL: "✗", WARN: "!", INFO: "·"}


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.rows.append((status, name, detail))
        print(f"  {_ICON[status]} {name}" + (f" — {detail}" if detail else ""))

    def section(self, title: str) -> None:
        print(f"\n{title}")

    def exit_code(self) -> int:
        failed = [r for r in self.rows if r[0] == FAIL]
        print()
        if failed:
            print(f"{len(failed)} check(s) failed. Fix those first — everything "
                  "downstream of a failure is unreliable.")
            return 1
        warned = [r for r in self.rows if r[0] == WARN]
        print("All critical checks passed." if not warned else
              f"Passed with {len(warned)} warning(s).")
        return 0


def _mask(value: str) -> str:
    """Describe a secret without revealing it."""
    if not value:
        return "NOT SET"
    return f"set (length {len(value)}, starts {value[:3]!r}…)"


# ---------------------------------------------------------------------------
def check_config(report: Report) -> None:
    report.section("1. Configuration")
    settings = get_settings()

    for name in ("GEMINI_API_KEY", "DEEPSEEK_API_KEY"):
        value = getattr(settings, name.lower())
        if name not in settings.required_keys:
            report.add(INFO, f"{name} not needed",
                       "the chat model is Gemini, which uses the same key")
            continue
        if not value:
            report.add(FAIL, name, "NOT SET")
        elif is_placeholder_secret(value):
            report.add(
                FAIL,
                f"{name} is still the .env.example placeholder",
                "the provider will answer HTTP 401. Put the real key in .env "
                "and restart the backend (and make sure it is not also "
                "exported in your shell, which takes precedence).",
            )
        else:
            report.add(PASS, name, _mask(value))

    try:
        config = resolve_llm()
        report.add(PASS, "chat model", config.describe())
        report.add(INFO, "chat endpoint", config.base_url)
    except ConfigError as exc:
        report.add(FAIL, "no usable chat model", str(exc))
    report.add(INFO, "qdrant", f"{settings.qdrant_url} / collection "
                               f"{settings.qdrant_collection!r}")

    for label, path in (("upload dir", settings.upload_dir),
                        ("data dir", settings.data_dir)):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".doctor-write-test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            report.add(PASS, f"{label} writable", str(path))
        except OSError as exc:
            report.add(FAIL, f"{label} not writable", f"{path}: {exc}")


def check_qdrant(report: Report) -> QdrantStorage | None:
    report.section("2. Vector store (Qdrant)")
    settings = get_settings()
    try:
        store = QdrantStorage()
    except VectorStoreError as exc:
        report.add(FAIL, "collection is incompatible with EMBED_DIM", str(exc))
        return None
    except Exception as exc:  # noqa: BLE001
        report.add(FAIL, "Qdrant unreachable",
                   f"{settings.qdrant_url}: {type(exc).__name__}. "
                   "Start it with `docker compose up -d qdrant`.")
        return None

    health = store.health()
    if health != "ok":
        report.add(FAIL, "Qdrant health", health)
        return None

    report.add(PASS, "Qdrant reachable", settings.qdrant_url)
    count = store.count()
    report.add(PASS if count else WARN, "points in collection",
               f"{count}" + ("" if count else " — nothing ingested yet"))

    documents = store.documents()
    if documents:
        for doc in documents:
            report.add(INFO, "indexed document", doc["filename"])
    return store


def check_embeddings(report: Report, store: QdrantStorage | None) -> None:
    report.section("3. Embeddings (Gemini)")
    settings = get_settings()
    try:
        vector = embed_query("diagnostic ping")
    except Exception as exc:  # noqa: BLE001
        report.add(FAIL, "embedding request", str(exc)[:300])
        return

    if len(vector) != settings.embed_dim:
        report.add(FAIL, "vector size mismatch",
                   f"model returned {len(vector)} dims but EMBED_DIM is "
                   f"{settings.embed_dim}")
    else:
        report.add(PASS, "query embedding", f"{len(vector)} dims")

    if store is not None:
        existing = store._existing_dim()
        if existing is not None and existing != len(vector):
            report.add(FAIL, "collection dimension mismatch",
                       f"collection stores {existing} dims, model produces "
                       f"{len(vector)}. Set EMBED_DIM={existing} or reset the "
                       "collection and re-ingest.")
        else:
            report.add(PASS, "collection dimension matches", f"{existing} dims")

    try:
        batch = embed_texts(["one", "two", "three"])
        report.add(PASS, "batch embedding", f"{len(batch)} vectors returned")
    except Exception as exc:  # noqa: BLE001
        report.add(FAIL, "batch embedding", str(exc)[:300])


def _chat(config: LLMConfig, messages: list[dict], max_tokens: int,
          temperature: float = 0.0) -> httpx.Response:
    return httpx.post(
        f"{config.base_url.rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {config.auth_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        },
        timeout=60.0,
    )


def _list_models(config: LLMConfig) -> list[str]:
    """Model ids this key can actually use (avoids guessing a retired name)."""
    try:
        response = httpx.get(
            f"{config.base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {config.auth_key}"},
            timeout=20.0,
        )
        if response.status_code >= 400:
            return []
        data = response.json().get("data", [])
        ids = [str(m.get("id", "")).removeprefix("models/") for m in data]
        return sorted(i for i in ids if i)
    except Exception:  # noqa: BLE001
        return []


def check_llm(report: Report) -> None:
    report.section("4. Language model (writes the answer)")
    try:
        config = resolve_llm()
    except ConfigError as exc:
        report.add(FAIL, "no provider configured", str(exc))
        return

    if is_placeholder_secret(config.auth_key):
        report.add(FAIL, f"{config.provider} key is a placeholder", "HTTP 401")
        return

    response = _chat(
        config, [{"role": "user", "content": "Reply with the word: ok"}], 16
    )

    if response.status_code == 401:
        variable = {"gemini": "GEMINI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}
        report.add(
            FAIL,
            f"{config.provider} rejected the key",
            f"HTTP 401 — check {variable.get(config.provider, 'the key')}",
        )
        return
    if response.status_code == 404:
        available = _list_models(config)
        report.add(
            FAIL,
            f"model {config.model!r} not found",
            "pick one of: " + (", ".join(available[:12]) or "could not list models"),
        )
        return
    if response.status_code >= 400:
        report.add(FAIL, f"{config.provider} error",
                   f"HTTP {response.status_code}: {response.text[:200]}")
        return

    try:
        reply = extract_answer(response.json())
    except Exception as exc:  # noqa: BLE001
        report.add(FAIL, "unexpected response shape", str(exc)[:200])
        return

    report.add(PASS, f"{config.provider} reachable ({config.model})",
               f"reply: {reply[:40]!r}")


def check_inngest(report: Report) -> None:
    report.section("5. Inngest dev server (only needed for the UI)")
    settings = get_settings()
    origin = settings.inngest_api_base.rsplit("/v1", 1)[0]
    try:
        response = httpx.get(origin, timeout=3.0)
        report.add(PASS, "dev server reachable",
                   f"{origin} (HTTP {response.status_code})")
    except Exception as exc:  # noqa: BLE001
        report.add(WARN, "dev server unreachable",
                   f"{origin}: {type(exc).__name__}. The UI needs it; this script "
                   "does not.")


def check_retrieval(report: Report, store: QdrantStorage | None, question: str) -> None:
    report.section(f"6. Retrieval — {question!r}")
    if store is None:
        report.add(FAIL, "skipped", "vector store unavailable")
        return
    settings = get_settings()
    try:
        hits = store.search(embed_query(question), top_k=settings.top_k_default)
    except Exception as exc:  # noqa: BLE001
        report.add(FAIL, "search", str(exc)[:300])
        return

    if not hits:
        report.add(FAIL, "no chunks retrieved",
                   "the collection is empty, or the document was never indexed. "
                   "Nothing downstream can answer from zero context.")
        return

    report.add(PASS, "chunks retrieved", f"{len(hits)} hit(s)")
    for hit in hits:
        report.add(INFO, f"{hit.filename} p.{hit.page}",
                   f"score {hit.score:.3f} · {hit.text[:70]}…")


def run_ask(question: str, report: Report) -> int:
    """Full local chain: embed -> search -> prompt -> LLM. No Inngest."""
    settings = get_settings()
    store = QdrantStorage()
    hits = store.search(embed_query(question), top_k=settings.top_k_default)
    context, citations = build_context(hits, settings.max_context_chars)
    if not context:
        print(f"\n{NO_ANSWER}")
        return 1

    print(f"\nUsing {len(hits)} chunk(s) from "
          f"{len({c.filename for c in citations})} document(s).\n")
    config = resolve_llm()
    response = _chat(
        config,
        build_messages(question, context),
        settings.llm_max_tokens,
        settings.llm_temperature,
    )
    if response.status_code >= 400:
        print(f"LLM error HTTP {response.status_code}: {response.text[:300]}")
        return 1

    print(extract_answer(response.json()))
    print("\nSources:")
    for citation in citations:
        print(f"  - {citation.filename} p.{citation.page}")
    return 0


def run_ingest(path: str, report: Report) -> int:
    """Chunk + embed + upsert one file, printing what each stage produced."""
    import uuid

    store = QdrantStorage()
    chunked = load_and_chunk_pdf(path)
    print(f"\n{chunked.filename}: {len(chunked.chunks)} chunks across "
          f"{chunked.num_pages} page(s)")
    vectors = embed_texts([c.text for c in chunked.chunks])
    source_id = uuid.uuid4().hex
    store.delete_source(source_id)
    ingested = store.upsert_chunks(
        source_id=source_id,
        filename=chunked.filename,
        chunks=chunked.chunks,
        vectors=vectors,
    )
    print(f"Upserted {ingested} chunk(s) as source_id={source_id}")
    print("Now try: python doctor.py --ask \"a question about this file\"")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ask", metavar="QUESTION",
                        help="run the whole RAG chain locally, bypassing Inngest")
    parser.add_argument("--ingest", metavar="PDF",
                        help="chunk, embed and index a PDF directly")
    args = parser.parse_args()

    report = Report()
    if args.ask:
        try:
            return run_ask(args.ask, report)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED: {type(exc).__name__}: {exc}")
            return 1
    if args.ingest:
        try:
            return run_ingest(args.ingest, report)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED: {type(exc).__name__}: {exc}")
            return 1

    print("RAG stack diagnostics")
    check_config(report)
    store = check_qdrant(report)
    check_embeddings(report, store)
    check_llm(report)
    check_inngest(report)
    check_retrieval(report, store, "What is this document about?")
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
