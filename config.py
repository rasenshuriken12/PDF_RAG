"""Central, validated configuration.

Every tunable comes from the environment (or `.env`). Nothing is read at import
time in a way that can crash the process: `get_settings()` is lazy so tests and
`--help` style imports work without secrets present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None or value.strip() == "" else value.strip()


def _int(name: str, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    raw = _str(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} must be <= {maximum}, got {value}")
    return value


def _float(name: str, default: float, *, minimum: float = 0.1) -> float:
    raw = _str(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


# Values shipped in .env.example. Sending one to a provider is always a bug.
_PLACEHOLDER_MARKERS = ("your-", "your_", "changeme", "placeholder", "<", "xxxx")


def is_placeholder_secret(value: str) -> bool:
    """True when a secret is empty or still the value from .env.example."""
    if not value or not value.strip():
        return True
    lowered = value.strip().lower()
    return any(lowered.startswith(m) or lowered == m for m in _PLACEHOLDER_MARKERS)


def _bool(name: str, default: bool = False) -> bool:
    raw = _str(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- secrets / providers -------------------------------------------------
    gemini_api_key: str = field(default_factory=lambda: _str("GEMINI_API_KEY"))
    deepseek_api_key: str = field(default_factory=lambda: _str("DEEPSEEK_API_KEY"))
    deepseek_base_url: str = field(
        default_factory=lambda: _str("DEEPSEEK_BASE_URL", " https://api.deepseek.com")
    )
    deepseek_model: str = field(
        default_factory=lambda: _str("DEEPSEEK_MODEL", "deepseek-chat")
    )

    # --- chat model selection ---------------------------------------------
    # "auto" (default) uses Gemini when its key is usable, else DeepSeek.
    llm_provider: str = field(
        default_factory=lambda: _str("LLM_PROVIDER", "auto").lower()
    )
    gemini_chat_model: str = field(
        default_factory=lambda: _str("GEMINI_CHAT_MODEL", "auto")  # "auto" asks the provider which chat models exist and picks one.
    )
    gemini_chat_base_url: str = field(
        default_factory=lambda: _str(
            "GEMINI_CHAT_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
    )

    # --- embeddings ----------------------------------------------------------
    embed_model: str = field(
        default_factory=lambda: _str("EMBED_MODEL", "gemini-embedding-001")
    )
    # gemini-embedding-001 native size is 3072. Changing this requires a fresh
    # Qdrant collection (the store detects the mismatch and tells you).
    embed_dim: int = field(default_factory=lambda: _int("EMBED_DIM", 3072, minimum=128))
    # Gemini rejects batches larger than 100 items per request.
    embed_batch_size: int = field(
        default_factory=lambda: _int("EMBED_BATCH_SIZE", 100, minimum=1, maximum=100)
    )
    embed_max_retries: int = field(
        default_factory=lambda: _int("EMBED_MAX_RETRIES", 4, minimum=0, maximum=10)
    )

    # --- vector store --------------------------------------------------------
    qdrant_url: str = field(
        default_factory=lambda: _str("QDRANT_URL", "http://localhost:6333")
    )
    qdrant_collection: str = field(
        default_factory=lambda: _str("QDRANT_COLLECTION", "docs")
    )
    qdrant_timeout_s: int = field(
        default_factory=lambda: _int("QDRANT_TIMEOUT_S", 30, minimum=5)
    )
    # Set to a directory to run Qdrant embedded (no server, no Docker).
    qdrant_local_path: str = field(
        default_factory=lambda: _str("QDRANT_LOCAL_PATH", "")
    )

    # --- chunking ------------------------------------------------------------
    chunk_size: int = field(
        default_factory=lambda: _int("CHUNK_SIZE", 900, minimum=100, maximum=2048)
    )
    chunk_overlap: int = field(
        default_factory=lambda: _int("CHUNK_OVERLAP", 150, minimum=0, maximum=512)
    )
    min_chunk_chars: int = field(
        default_factory=lambda: _int("MIN_CHUNK_CHARS", 20, minimum=0)
    )

    # --- retrieval / generation ---------------------------------------------
    top_k_default: int = field(
        default_factory=lambda: _int("TOP_K_DEFAULT", 6, minimum=1, maximum=50)
    )
    top_k_max: int = field(
        default_factory=lambda: _int("TOP_K_MAX", 20, minimum=1, maximum=100)
    )
    # Hard cap on characters of retrieved text sent to the LLM (cost/latency
    # guard and a prompt-injection surface reduction).
    max_context_chars: int = field(
        default_factory=lambda: _int("MAX_CONTEXT_CHARS", 12000, minimum=1000)
    )
    llm_max_tokens: int = field(
        default_factory=lambda: _int("LLM_MAX_TOKENS", 1024, minimum=64)
    )
    llm_temperature: float = field(
        default_factory=lambda: _float("LLM_TEMPERATURE", 0.2, minimum=0.0)
    )

    # --- uploads -------------------------------------------------------------
    upload_dir: Path = field(
        default_factory=lambda: Path(_str("UPLOAD_DIR", str(BASE_DIR / "uploads")))
    )
    data_dir: Path = field(
        default_factory=lambda: Path(_str("DATA_DIR", str(BASE_DIR / "data")))
    )
    max_upload_mb: int = field(
        default_factory=lambda: _int("MAX_UPLOAD_MB", 25, minimum=1, maximum=512)
    )
    max_pages: int = field(
        default_factory=lambda: _int("MAX_PAGES", 400, minimum=1, maximum=5000)
    )

    # --- inngest -------------------------------------------------------------
    inngest_app_id: str = field(
        default_factory=lambda: _str("INNGEST_APP_ID", "rag_app")
    )
    inngest_is_production: bool = field(
        default_factory=lambda: _bool("INNGEST_IS_PRODUCTION", False)
    )
    inngest_api_base: str = field(
        default_factory=lambda: _str("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")
    )
    inngest_concurrency: int = field(
        default_factory=lambda: _int("INNGEST_CONCURRENCY", 4, minimum=1, maximum=50)
    )

    # --- jobs / API ----------------------------------------------------------
    job_timeout_s: float = field(
        default_factory=lambda: _float("JOB_TIMEOUT_S", 180.0, minimum=5.0)
    )
    # Jobs left queued/running longer than this are reported as failed instead
    # of letting the UI wait forever.
    job_stale_after_s: float = field(
        default_factory=lambda: _float("JOB_STALE_AFTER_S", 240.0, minimum=10.0)
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def resolved_llm_provider(self) -> str:
        """Which provider writes answers: explicit choice, or the one we have a key for."""
        choice = self.llm_provider
        if choice in ("gemini", "deepseek"):
            return choice
        if not is_placeholder_secret(self.gemini_api_key):
            return "gemini"
        if not is_placeholder_secret(self.deepseek_api_key):
            return "deepseek"
        return ""

    @property
    def required_keys(self) -> list[str]:
        """Only the keys the resolved configuration actually needs.

        Gemini is always required (embeddings). DeepSeek is required only when
        it is the chosen chat provider, so a Gemini-only setup is valid.
        """
        keys = ["GEMINI_API_KEY"]
        if self.resolved_llm_provider() == "deepseek":
            keys.append("DEEPSEEK_API_KEY")
        return keys

    @property
    def missing_keys(self) -> list[str]:
        """Names (never values) of required secrets that are absent."""
        return [k for k in self.required_keys if not getattr(self, k.lower())]

    @property
    def placeholder_keys(self) -> list[str]:
        """Required secrets still holding the .env.example placeholder."""
        return [
            k
            for k in self.required_keys
            if getattr(self, k.lower()) and is_placeholder_secret(getattr(self, k.lower()))
        ]

    def key_status(self, name: str) -> str:
        """Describe a secret without revealing it (safe for logs)."""
        value = getattr(self, name.lower(), "") or ""
        if not value:
            return "missing"
        if is_placeholder_secret(value):
            return f"PLACEHOLDER (length {len(value)})"
        return f"set (length {len(value)})"

    def require_keys(self) -> None:
        missing = self.missing_keys
        if missing:
            raise ConfigError(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill them in."
            )
        if not self.resolved_llm_provider():
            raise ConfigError(
                "No usable language-model key found. Set GEMINI_API_KEY (it can "
                "do both embeddings and answers, and has a free tier) or "
                "DEEPSEEK_API_KEY."
            )
        placeholders = self.placeholder_keys
        if placeholders:
            raise ConfigError(
                "These variables still hold the placeholder value from "
                ".env.example: "
                + ", ".join(placeholders)
                + ". Put the real key in .env and restart the backend — it is "
                "read once at startup, so editing .env alone changes nothing. "
                "Note that a variable already exported in your shell takes "
                "precedence over .env."
            )

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings


def reset_settings_cache() -> None:
    """Test helper: re-read the environment."""
    get_settings.cache_clear()
