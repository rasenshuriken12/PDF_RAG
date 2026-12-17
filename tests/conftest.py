"""Test configuration.

Environment is set *before* any project module is imported, because
``main.py`` reads settings at import time.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="rag-tests-"))

os.environ.update(
    {
        "GEMINI_API_KEY": "test-gemini-key",
        "DEEPSEEK_API_KEY": "test-deepseek-key",
        "UPLOAD_DIR": str(_TMP / "uploads"),
        "DATA_DIR": str(_TMP / "data"),
        # Port 9 (discard) refuses instantly, so /health does not wait.
        "INNGEST_API_BASE": "http://127.0.0.1:9/v1",
        "QDRANT_URL": "http://127.0.0.1:9",
        "EMBED_BATCH_SIZE": "100",
        "EMBED_MAX_RETRIES": "0",
        "MAX_UPLOAD_MB": "2",
    }
)

import pytest  # noqa: E402

from config import reset_settings_cache  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_settings():
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def tmp_dir() -> Path:
    return Path(tempfile.mkdtemp(dir=_TMP))


@pytest.fixture
def fake_pdf(tmp_dir: Path) -> Path:
    """A file that passes the %PDF- signature check (not parsed in these tests)."""
    path = tmp_dir / "sample.pdf"
    path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n")
    return path
