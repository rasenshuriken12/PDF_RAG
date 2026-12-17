"""PDF loading, page-aware chunking and Gemini embeddings.

Fixes over the original version
-------------------------------
* Chunks carry the page number, so answers can cite "file.pdf p.3".
* Every page is validated: a scanned/empty PDF raises ``EmptyDocumentError``
  instead of reaching Qdrant and dying with ``ValueError: Empty update request``.
* Uploads are validated by size, extension and ``%PDF-`` magic bytes before
  anything parses them.
* Embeddings are sent in batches of at most 100 (the provider's per-request cap)
  with bounded retries on 429/5xx, instead of one giant request that fails on
  any document with more than a hundred chunks.
* The Gemini client is created lazily, so importing this module never needs a
  key (tests, CI and `--help` all work).
"""

from __future__ import annotations

import logging
import os
import random
import time
from pathlib import Path

from google import genai
from google.genai import types
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

from config import get_settings
from custom_types import Chunk, RAGChunkAndSrc

logger = logging.getLogger(__name__)

_PDF_MAGIC = b"%PDF-"
_RETRYABLE_HINTS = ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE")


class PDFValidationError(ValueError):
    """The uploaded file is not a usable PDF."""


class EmptyDocumentError(ValueError):
    """The PDF parsed successfully but contains no extractable text."""


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def validate_pdf(path: str | Path, *, max_bytes: int | None = None) -> Path:
    """Cheap, side-effect-free checks before we spend time parsing."""
    settings = get_settings()
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise PDFValidationError(f"File not found: {pdf_path.name}")
    if pdf_path.suffix.lower() != ".pdf":
        raise PDFValidationError(f"{pdf_path.name} is not a .pdf file")
    size = pdf_path.stat().st_size
    limit = max_bytes if max_bytes is not None else settings.max_upload_bytes
    if size == 0:
        raise PDFValidationError(f"{pdf_path.name} is empty")
    if size > limit:
        raise PDFValidationError(
            f"{pdf_path.name} is {size / 1_048_576:.1f} MB; the limit is "
            f"{limit / 1_048_576:.1f} MB"
        )
    with pdf_path.open("rb") as fh:
        if fh.read(len(_PDF_MAGIC)) != _PDF_MAGIC:
            raise PDFValidationError(
                f"{pdf_path.name} is not a valid PDF (bad file signature)"
            )
    return pdf_path


def sanitize_filename(name: str, *, fallback: str = "document.pdf") -> str:
    """Strip directories and unsafe characters from a client-supplied name.

    Guards against ``../../etc/passwd`` style names and shell/URL hostile input.
    """
    base = os.path.basename(name.replace("\\", "/")).strip()
    base = "".join(ch for ch in base if ch.isprintable())
    base = base.replace("\x00", "")
    safe = "".join(ch if (ch.isalnum() or ch in " ._-()") else "_" for ch in base)
    safe = " ".join(safe.split()).strip(" .")
    if not safe:
        return fallback
    if not safe.lower().endswith(".pdf"):
        safe = f"{safe}.pdf"
    return safe[:120]


# ---------------------------------------------------------------------------
# chunking
# ---------------------------------------------------------------------------
def _splitter() -> SentenceSplitter:
    settings = get_settings()
    return SentenceSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def extract_pages(path: str | Path) -> list[tuple[int, str]]:
    """Return ``[(page_number, text), ...]`` with 1-based page numbers."""
    settings = get_settings()
    try:
        documents = PDFReader().load_data(file=str(path))
    except Exception as exc:  # pypdf raises a family of errors
        raise PDFValidationError(
            f"Could not read {Path(path).name}: {exc}. If the file is "
            "password protected, remove the protection first."
        ) from exc

    if len(documents) > settings.max_pages:
        raise PDFValidationError(
            f"{Path(path).name} has {len(documents)} pages; the limit is "
            f"{settings.max_pages}"
        )

    pages: list[tuple[int, str]] = []
    for idx, doc in enumerate(documents):
        page_no = idx + 1
        label = (doc.metadata or {}).get("page_label")
        if isinstance(label, str) and label.isdigit():
            page_no = int(label)
        text = getattr(doc, "text", None) or ""
        pages.append((page_no, text))
    return pages


def chunk_pdf(path: str | Path, filename: str) -> RAGChunkAndSrc:
    """Split a PDF into page-attributed chunks."""
    settings = get_settings()
    pages = extract_pages(path)
    splitter = _splitter()

    chunks: list[Chunk] = []
    for page_no, text in pages:
        if not text or not text.strip():
            continue
        for index, piece in enumerate(splitter.split_text(text)):
            cleaned = " ".join(piece.split())
            if len(cleaned) < settings.min_chunk_chars:
                continue
            chunks.append(Chunk(text=cleaned, page=page_no, index=index))

    if not chunks:
        raise EmptyDocumentError(
            f"No extractable text in {filename}. It is probably a scanned "
            "image-only PDF — run OCR (e.g. `ocrmypdf`) before uploading."
        )

    return RAGChunkAndSrc(
        chunks=chunks,
        source_id=Path(path).stem,
        filename=filename,
        num_pages=len(pages),
    )


def load_and_chunk_pdf(path: str | Path, filename: str | None = None) -> RAGChunkAndSrc:
    """Backwards-compatible entry point used by the Inngest step."""
    pdf_path = validate_pdf(path)
    return chunk_pdf(pdf_path, filename or pdf_path.name)


# ---------------------------------------------------------------------------
# embeddings
# ---------------------------------------------------------------------------
_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        settings = get_settings()
        if not settings.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add it."
            )
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def _is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and (code == 429 or 500 <= code < 600):
        return True
    text = f"{type(exc).__name__}: {exc}"
    return any(hint in text for hint in _RETRYABLE_HINTS)


def _embed_batch(texts: list[str], task_type: str) -> list[list[float]]:
    settings = get_settings()
    delay = 1.0
    last_exc: Exception | None = None

    for attempt in range(settings.embed_max_retries + 1):
        try:
            response = get_client().models.embed_content(
                model=settings.embed_model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=settings.embed_dim,
                ),
            )
            embeddings = list(response.embeddings or [])
            if len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Embedding count mismatch: sent {len(texts)}, "
                    f"received {len(embeddings)}"
                )
            return [list(e.values or []) for e in embeddings]
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last_exc = exc
            if attempt >= settings.embed_max_retries or not _is_retryable(exc):
                break
            sleep_for = delay + random.uniform(0, 0.4)
            logger.warning(
                "Embedding attempt %s/%s failed (%s); retrying in %.1fs",
                attempt + 1,
                settings.embed_max_retries + 1,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)
            delay = min(delay * 2, 20.0)

    raise RuntimeError(f"Embedding request failed: {last_exc}") from last_exc


def embed_texts(
    texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:
    """Embed ``texts`` in provider-sized batches, preserving order."""
    settings = get_settings()
    if not texts:
        return []

    cleaned = [t if t.strip() else " " for t in texts]
    vectors: list[list[float]] = []
    batch_size = settings.embed_batch_size
    for start in range(0, len(cleaned), batch_size):
        batch = cleaned[start : start + batch_size]
        vectors.extend(_embed_batch(batch, task_type))
    return vectors


def embed_query(text: str) -> list[float]:
    """Embed a search query with the query-side task type."""
    vectors = embed_texts([text], task_type="RETRIEVAL_QUERY")
    if not vectors:
        raise RuntimeError("Query embedding returned no vector")
    return vectors[0]
