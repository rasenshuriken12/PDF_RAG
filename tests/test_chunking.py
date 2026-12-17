"""Chunking, validation and filename-safety tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import data_loader
from data_loader import (
    EmptyDocumentError,
    PDFValidationError,
    chunk_pdf,
    load_and_chunk_pdf,
    sanitize_filename,
    validate_pdf,
)


def _fake_reader(pages: list[tuple[int, str]]):
    """Patch PDFReader.load_data with canned per-page text."""

    class _Reader:
        def load_data(self, file: str):  # noqa: ARG002
            return [
                SimpleNamespace(text=text, metadata={"page_label": str(page)})
                for page, text in pages
            ]

    return lambda: _Reader()


def test_chunks_carry_page_numbers(monkeypatch):
    pages = [
        (1, "Alpha page text. " * 40),
        (2, "Beta page text. " * 40),
    ]
    monkeypatch.setattr(data_loader, "PDFReader", _fake_reader(pages))

    result = chunk_pdf("ignored.pdf", "doc.pdf")

    assert result.filename == "doc.pdf"
    assert result.num_pages == 2
    assert {c.page for c in result.chunks} == {1, 2}
    # every chunk belongs to a real page and has non-empty text
    assert all(c.page in (1, 2) and c.text.strip() for c in result.chunks)


def test_blank_pages_are_skipped(monkeypatch):
    monkeypatch.setattr(
        data_loader, "PDFReader", _fake_reader([(1, ""), (2, "Real content here. " * 30)])
    )
    result = chunk_pdf("x.pdf", "x.pdf")
    assert {c.page for c in result.chunks} == {2}


def test_scanned_pdf_raises_instead_of_crashing_qdrant(monkeypatch):
    """The old code sent an empty list to Qdrant -> ValueError: Empty update request."""
    monkeypatch.setattr(data_loader, "PDFReader", _fake_reader([(1, "   "), (2, "")]))
    with pytest.raises(EmptyDocumentError) as excinfo:
        chunk_pdf("scan.pdf", "scan.pdf")
    assert "OCR" in str(excinfo.value)


def test_unreadable_pdf_raises_validation_error(monkeypatch):
    class _Boom:
        def load_data(self, file: str):  # noqa: ARG002
            raise RuntimeError("bad xref")

    monkeypatch.setattr(data_loader, "PDFReader", lambda: _Boom())
    with pytest.raises(PDFValidationError):
        chunk_pdf("broken.pdf", "broken.pdf")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("/absolute/path/Report Final.pdf", "Report Final.pdf"),
        ("weird<>name|.pdf", "weird__name_.pdf"),
        ("", "document.pdf"),
        ("résumé.pdf", "résumé.pdf"),  # non-ASCII names are preserved
    ],
)
def test_sanitize_filename_blocks_traversal(raw, expected):
    result = sanitize_filename(raw)
    assert result == expected
    assert "/" not in result and "\\" not in result and ".." not in result


def test_validate_pdf_rejects_wrong_extension(tmp_dir: Path):
    path = tmp_dir / "notes.txt"
    path.write_bytes(b"%PDF-1.4 hello")
    with pytest.raises(PDFValidationError):
        validate_pdf(path)


def test_validate_pdf_rejects_bad_signature(tmp_dir: Path):
    path = tmp_dir / "fake.pdf"
    path.write_bytes(b"<html>not a pdf</html>")
    with pytest.raises(PDFValidationError) as excinfo:
        validate_pdf(path)
    assert "signature" in str(excinfo.value)


def test_validate_pdf_enforces_size_limit(tmp_dir: Path, monkeypatch):
    path = tmp_dir / "big.pdf"
    path.write_bytes(b"%PDF-1.4" + b"0" * 5000)
    with pytest.raises(PDFValidationError) as excinfo:
        validate_pdf(path, max_bytes=1000)
    assert "limit" in str(excinfo.value)


def test_load_and_chunk_pdf_validates_before_parsing(monkeypatch, fake_pdf: Path):
    monkeypatch.setattr(data_loader, "PDFReader", _fake_reader([(1, "Hello world. " * 20)]))
    result = load_and_chunk_pdf(fake_pdf, "sample.pdf")
    assert result.chunks and result.filename == "sample.pdf"
