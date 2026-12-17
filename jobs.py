"""Durable job + document store (SQLite, stdlib only).

Why this exists
---------------
The original UI polled the Inngest dev server directly and waited for the exact
string ``"Completed"``. Any other terminal value (or a run row that had not been
written yet) fell through to a 120 second timeout with no explanation.

The backend now owns job state:

* the API creates a job row and returns its id,
* the Inngest function writes status/results into the same row,
* the UI polls ``GET /api/jobs/{job_id}``.

That removes the dependency on dev-server response shapes entirely and gives
every failure a readable message. One connection per operation keeps it safe
across the uvicorn threads and the Inngest worker.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

from custom_types import (
    DocumentRecord,
    JobKind,
    JobRecord,
    JobStatus,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,
    message     TEXT NOT NULL DEFAULT '',
    error       TEXT,
    result      TEXT,
    source_id   TEXT,
    run_id      TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_source ON jobs(source_id);

CREATE TABLE IF NOT EXISTS documents (
    source_id   TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    status      TEXT NOT NULL,
    pages       INTEGER NOT NULL DEFAULT 0,
    chunks      INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
"""


class JobStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            self._migrate(conn)

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Add columns introduced after the first release (existing DBs)."""
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
        if "run_id" not in columns:
            conn.execute("ALTER TABLE jobs ADD COLUMN run_id TEXT")

    # -- plumbing ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    # -- jobs -------------------------------------------------------------
    def create_job(
        self,
        kind: JobKind,
        *,
        job_id: str | None = None,
        source_id: str | None = None,
        message: str = "",
    ) -> JobRecord:
        job_id = job_id or uuid.uuid4().hex
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO jobs"
                " (job_id, kind, status, message, error, result, source_id,"
                "  created_at, updated_at)"
                " VALUES (?, ?, ?, ?, NULL, NULL, ?, ?, ?)",
                (
                    job_id,
                    kind.value,
                    JobStatus.QUEUED.value,
                    message,
                    source_id,
                    now,
                    now,
                ),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def set_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        message: str | None = None,
        error: str | None = None,
    ) -> None:
        sets = ["status = ?", "updated_at = ?"]
        params: list[object] = [status.value, time.time()]
        if message is not None:
            sets.append("message = ?")
            params.append(message)
        if error is not None:
            sets.append("error = ?")
            params.append(error)
        params.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", params)

    def set_run_id(self, job_id: str, run_id: str | None) -> None:
        if not run_id:
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET run_id = ?, updated_at = ? WHERE job_id = ?",
                (run_id, time.time(), job_id),
            )

    def set_result(self, job_id: str, result: dict, *, message: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, result = ?, error = NULL,"
                " message = ?, updated_at = ? WHERE job_id = ?",
                (
                    JobStatus.COMPLETED.value,
                    json.dumps(result),
                    message,
                    time.time(),
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def list_jobs(self, *, limit: int = 50) -> list[JobRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    def purge_stale_jobs(self, older_than_s: float) -> int:
        """Fail jobs that never reported back, so the UI cannot hang forever."""
        cutoff = time.time() - older_than_s
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status = ?, error = ?, updated_at = ?"
                " WHERE status IN (?, ?) AND updated_at < ?",
                (
                    JobStatus.FAILED.value,
                    "The worker never reported a result. Check that the Inngest "
                    "dev server and the FastAPI worker are both running.",
                    time.time(),
                    JobStatus.QUEUED.value,
                    JobStatus.RUNNING.value,
                    cutoff,
                ),
            )
            return cur.rowcount

    # -- documents --------------------------------------------------------
    def upsert_document(
        self,
        *,
        source_id: str,
        filename: str,
        status: JobStatus,
        pages: int = 0,
        chunks: int = 0,
        error: str | None = None,
    ) -> DocumentRecord:
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents"
                " (source_id, filename, status, pages, chunks, error,"
                "  created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(source_id) DO UPDATE SET"
                "  filename = excluded.filename,"
                "  status = excluded.status,"
                "  pages = excluded.pages,"
                "  chunks = excluded.chunks,"
                "  error = excluded.error,"
                "  updated_at = excluded.updated_at",
                (source_id, filename, status.value, pages, chunks, error, now, now),
            )
        return self.get_document(source_id)  # type: ignore[return-value]

    def get_document(self, source_id: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE source_id = ?", (source_id,)
            ).fetchone()
        return _row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [_row_to_document(r) for r in rows]

    def delete_document(self, source_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE source_id = ?", (source_id,))
            conn.execute("DELETE FROM jobs WHERE source_id = ?", (source_id,))
        return cur.rowcount > 0


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_id=row["job_id"],
        kind=JobKind(row["kind"]),
        status=JobStatus(row["status"]),
        message=row["message"] or "",
        error=row["error"],
        result=json.loads(row["result"]) if row["result"] else None,
        source_id=row["source_id"],
        run_id=row["run_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(
        source_id=row["source_id"],
        filename=row["filename"],
        status=JobStatus(row["status"]),
        pages=row["pages"],
        chunks=row["chunks"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
