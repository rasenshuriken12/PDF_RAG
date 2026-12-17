"""Qdrant wrapper: upsert with metadata, filtered search, per-document delete.

Fixes over the original version
-------------------------------
* Payload now carries ``filename`` and ``page`` so answers can cite pages and
  the UI can filter/group by document.
* ``search`` accepts a document filter (multi-PDF: ask about one file or all).
* ``delete_source`` removes a document's vectors (delete-by-document feature).
* The collection's vector size is checked on startup; a stale collection built
  with a different embedding size now raises a readable error instead of
  failing later with ``Vector dimension error``.
* Chunk ids are deterministic per (source, page, chunk) so re-ingesting a file
  replaces it instead of duplicating it.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from config import get_settings
from custom_types import Chunk, SearchHit

logger = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6f1d0f0a-6c3e-4f4a-9f0e-1f2a3b4c5d6e")


class VectorStoreError(RuntimeError):
    pass


class QdrantStorage:
    def __init__(
        self,
        url: str | None = None,
        collection: str | None = None,
        dim: int | None = None,
        timeout: int | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        settings = get_settings()
        self.dim = dim if dim is not None else settings.embed_dim
        self.collection = collection or settings.qdrant_collection
        if client is not None:
            self.client = client
            self.url = "injected client"
        elif settings.qdrant_local_path:
            # Embedded mode: useful for tests and for running without Docker.
            self.client = QdrantClient(path=settings.qdrant_local_path)
            self.url = f"embedded at {settings.qdrant_local_path}"
        else:
            self.url = url or settings.qdrant_url
            self.client = QdrantClient(
                url=self.url,
                timeout=timeout or settings.qdrant_timeout_s,
            )
        self._init_error: str | None = None
        try:
            self._ensure_collection()
        except VectorStoreError:
            # A dimension mismatch is a configuration bug: fail loudly, now.
            raise
        except Exception as exc:  # noqa: BLE001 - server may simply be down
            # A transient connection problem must not crash /health or import;
            # the first real operation reports it through ensure_ready().
            self._init_error = self._unreachable_hint(exc)
            logger.warning("Qdrant not reachable at startup: %s", self._init_error)

    def _unreachable_hint(self, exc: Exception) -> str:
        """Explain *how to fix* an unreachable server, not just that it failed."""
        return (
            f"Qdrant is not reachable at {self.url}. Start it with "
            "`docker compose up -d qdrant`, or set QDRANT_LOCAL_PATH to a "
            f"directory in .env to run Qdrant embedded. ({type(exc).__name__})"
        )

    def ensure_ready(self) -> None:
        """Verify the collection exists, retrying a connection that was down."""
        if self._init_error is not None:
            try:
                self._ensure_collection()
            except VectorStoreError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._init_error = self._unreachable_hint(exc)
                raise VectorStoreError(self._init_error) from exc
            self._init_error = None

    # -- schema -----------------------------------------------------------
    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
            logger.info(
                "Created Qdrant collection %r (dim=%s, cosine)", self.collection, self.dim
            )
            return

        existing = self._existing_dim()
        if existing is not None and existing != self.dim:
            raise VectorStoreError(
                f"Qdrant collection {self.collection!r} stores {existing}-dim vectors "
                f"but EMBED_DIM is {self.dim}. Either set EMBED_DIM={existing} or "
                f"delete the collection (POST /api/admin/reset) and re-ingest."
            )

    def _existing_dim(self) -> int | None:
        try:
            vectors = self.client.get_collection(self.collection).config.params.vectors
        except Exception:  # pragma: no cover - very old server
            return None
        size = getattr(vectors, "size", None)
        return int(size) if isinstance(size, int) else None

    # -- writes -----------------------------------------------------------
    @staticmethod
    def point_id(source_id: str, page: int, index: int) -> str:
        return str(uuid.uuid5(_NAMESPACE, f"{source_id}:{page}:{index}"))

    def upsert_chunks(
        self,
        *,
        source_id: str,
        filename: str,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> int:
        self.ensure_ready()
        if not chunks:
            return 0
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"{len(chunks)} chunks but {len(vectors)} vectors"
            )

        ingested_at = time.time()
        points = [
            PointStruct(
                id=self.point_id(source_id, chunk.page, chunk.index),
                vector=vectors[i],
                payload={
                    "source_id": source_id,
                    "filename": filename,
                    "page": chunk.page,
                    "chunk_index": chunk.index,
                    "text": chunk.text,
                    "ingested_at": ingested_at,
                },
            )
            for i, chunk in enumerate(chunks)
        ]
        # Batched so a large PDF does not exceed the server's request limit.
        for start in range(0, len(points), 256):
            self.client.upsert(
                collection_name=self.collection,
                points=points[start : start + 256],
            )
        return len(points)

    def delete_source(self, source_id: str) -> None:
        self.ensure_ready()
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="source_id", match=MatchValue(value=source_id)
                        )
                    ]
                )
            ),
            wait=True,
        )

    # -- reads ------------------------------------------------------------
    def search(
        self,
        query_vector: list[float],
        top_k: int = 6,
        *,
        source_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        self.ensure_ready()
        query_filter = None
        if source_ids:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="source_id", match=MatchAny(any=list(source_ids))
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            query_filter=query_filter,
            with_payload=True,
            limit=top_k,
        )

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            text = (payload.get("text") or "").strip()
            if not text:
                continue
            hits.append(
                SearchHit(
                    text=text,
                    source_id=str(payload.get("source_id", "")),
                    filename=str(payload.get("filename", "unknown")),
                    page=int(payload.get("page") or 0),
                    score=float(getattr(point, "score", 0.0) or 0.0),
                )
            )
        return hits

    def count(self) -> int:
        try:
            return int(self.client.count(self.collection, exact=True).count)
        except Exception:  # pragma: no cover
            return 0

    def documents(self) -> list[dict]:
        """Distinct documents currently indexed (for cross-checks/UI)."""
        seen: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=["source_id", "filename"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                source_id = payload.get("source_id")
                if source_id and source_id not in seen:
                    seen[source_id] = {
                        "source_id": source_id,
                        "filename": payload.get("filename", "unknown"),
                    }
            if offset is None:
                break
        return sorted(seen.values(), key=lambda d: d["filename"])

    def health(self) -> str:
        if self._init_error is not None:
            return f"error: {self._init_error}"
        try:
            self.client.get_collections()
            return "ok"
        except Exception as exc:  # noqa: BLE001
            return f"error: {exc}"


def default_store() -> QdrantStorage:
    """Store built from settings (used by the API and the Inngest steps)."""
    return QdrantStorage()


def store_from_path(_: Path) -> QdrantStorage:  # pragma: no cover - compat shim
    return default_store()
