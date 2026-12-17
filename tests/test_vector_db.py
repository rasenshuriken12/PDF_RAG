"""Vector store behaviour against Qdrant's in-memory local mode."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from custom_types import Chunk
from vector_db import QdrantStorage, VectorStoreError

DIM = 8


def _store(collection: str = "docs") -> QdrantStorage:
    return QdrantStorage(
        client=QdrantClient(location=":memory:"), collection=collection, dim=DIM
    )


def _vec(seed: float) -> list[float]:
    return [seed] * DIM


def test_upsert_and_search_returns_metadata():
    store = _store()
    store.upsert_chunks(
        source_id="doc-a",
        filename="alpha.pdf",
        chunks=[Chunk(text="alpha content", page=1, index=0)],
        vectors=[_vec(0.1)],
    )
    hits = store.search(_vec(0.1), top_k=3)
    assert len(hits) == 1
    assert hits[0].filename == "alpha.pdf"
    assert hits[0].page == 1
    assert hits[0].source_id == "doc-a"


def test_multiple_documents_coexist_and_can_be_filtered():
    store = _store()
    store.upsert_chunks(
        source_id="doc-a",
        filename="alpha.pdf",
        chunks=[Chunk(text="alpha content", page=1, index=0)],
        vectors=[_vec(0.1)],
    )
    store.upsert_chunks(
        source_id="doc-b",
        filename="beta.pdf",
        chunks=[Chunk(text="beta content", page=4, index=0)],
        vectors=[_vec(0.1)],
    )

    everything = store.search(_vec(0.1), top_k=5)
    assert {h.filename for h in everything} == {"alpha.pdf", "beta.pdf"}

    only_beta = store.search(_vec(0.1), top_k=5, source_ids=["doc-b"])
    assert [h.filename for h in only_beta] == ["beta.pdf"]


def test_reingest_does_not_duplicate_chunks():
    store = _store()
    chunk = Chunk(text="same text", page=1, index=0)
    store.upsert_chunks(
        source_id="doc-a", filename="a.pdf", chunks=[chunk], vectors=[_vec(0.1)]
    )
    store.upsert_chunks(
        source_id="doc-a", filename="a.pdf", chunks=[chunk], vectors=[_vec(0.1)]
    )
    assert store.count() == 1


def test_delete_source_removes_only_that_document():
    store = _store()
    store.upsert_chunks(
        source_id="doc-a",
        filename="a.pdf",
        chunks=[Chunk(text="a", page=1, index=0)],
        vectors=[_vec(0.1)],
    )
    store.upsert_chunks(
        source_id="doc-b",
        filename="b.pdf",
        chunks=[Chunk(text="b", page=1, index=0)],
        vectors=[_vec(0.2)],
    )
    store.delete_source("doc-a")

    assert [h.source_id for h in store.search(_vec(0.1), top_k=5)] == ["doc-b"]


def test_dimension_mismatch_raises_readable_error():
    client = QdrantClient(location=":memory:")
    QdrantStorage(client=client, collection="docs", dim=4)
    with pytest.raises(VectorStoreError) as excinfo:
        QdrantStorage(client=client, collection="docs", dim=8)
    assert "EMBED_DIM" in str(excinfo.value)


def test_upsert_rejects_mismatched_vector_count():
    store = _store()
    with pytest.raises(VectorStoreError):
        store.upsert_chunks(
            source_id="x",
            filename="x.pdf",
            chunks=[Chunk(text="a", page=1, index=0)],
            vectors=[],
        )


def test_documents_lists_distinct_sources():
    store = _store()
    for source in ("a", "b"):
        store.upsert_chunks(
            source_id=source,
            filename=f"{source}.pdf",
            chunks=[
                Chunk(text="one", page=1, index=0),
                Chunk(text="two", page=2, index=0),
            ],
            vectors=[_vec(0.1), _vec(0.2)],
        )
    assert sorted(d["filename"] for d in store.documents()) == ["a.pdf", "b.pdf"]


def test_embedded_mode_via_local_path(tmp_path, monkeypatch):
    """QDRANT_LOCAL_PATH lets the whole stack run without Docker."""
    from config import reset_settings_cache

    monkeypatch.setenv("QDRANT_LOCAL_PATH", str(tmp_path / "qdrant"))
    reset_settings_cache()

    store = QdrantStorage(collection="docs", dim=DIM)
    assert store.health() == "ok"
    store.upsert_chunks(
        source_id="local",
        filename="local.pdf",
        chunks=[Chunk(text="embedded mode works", page=1, index=0)],
        vectors=[_vec(0.3)],
    )
    assert store.count() == 1
    assert store.search(_vec(0.3), top_k=1)[0].filename == "local.pdf"
