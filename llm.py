"""Language-model selection.

The app uses **two** providers, for two different jobs:

* **Gemini** (`GEMINI_API_KEY`) — embeddings. Always required.
* **A chat model** — the answer generation. Either Gemini or DeepSeek.

Both chat providers expose an OpenAI-compatible `/chat/completions` endpoint, so
one code path drives both; only the base URL, key and model differ. `LLM_PROVIDER=auto`
(default) picks Gemini when its key is usable, otherwise DeepSeek.
"""

from __future__ import annotations

import dataclasses
import re

import httpx
from inngest.experimental import ai

from config import ConfigError, Settings, get_settings, is_placeholder_secret

GEMINI_CHAT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Model families that cannot answer a chat request.
_NON_CHAT_MARKERS = (
    "embedding",
    "embed",
    "aqa",
    "imagen",
    "image",
    "veo",
    "tts",
    "audio",
    "live",
    "native-audio",
)

# Resolved once per base URL; a restart re-reads the environment anyway.
_MODEL_CACHE: dict[str, str] = {}


def pick_model(ids: list[str]) -> str | None:
    """Choose the best chat model from a provider's model list.

    Prefers fast/cheap `flash` models over `pro`, skips previews and
    non-chat families, and takes the highest version number when tied.
    """

    def score(model_id: str) -> int:
        lowered = model_id.lower()
        if not lowered or any(marker in lowered for marker in _NON_CHAT_MARKERS):
            return -1000
        points = 0
        if "gemini" in lowered:
            points += 10
        if "flash" in lowered:
            points += 50
        if "pro" in lowered:
            points += 5
        if "lite" in lowered:
            points -= 20
        if "preview" in lowered or "exp" in lowered:
            points -= 15
        if "thinking" in lowered:
            points -= 10
        version = re.findall(r"\d+(?:\.\d+)?", lowered)
        if version:
            points += int(float(version[0]) * 2)
        return points

    candidates = [i for i in ids if score(i) > -1000]
    if not candidates:
        return None
    return max(candidates, key=score)


def list_models(config: LLMConfig) -> list[str]:
    """Model ids this key can actually use."""
    try:
        response = httpx.get(
            f"{config.base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {config.auth_key}"},
            timeout=20.0,
        )
        if response.status_code >= 400:
            return []
        data = response.json().get("data", [])
    except Exception:  # noqa: BLE001 - reported by the caller
        return []
    ids = [str(m.get("id", "")).removeprefix("models/") for m in data]
    return sorted(i for i in ids if i)


def _resolve_auto_model(config: LLMConfig) -> str:
    cached = _MODEL_CACHE.get(config.base_url)
    if cached:
        return cached

    available = list_models(config)
    chosen = pick_model(available)
    if not chosen:
        raise ConfigError(
            "Could not choose a chat model automatically. "
            + (
                "This key can use: " + ", ".join(available[:15])
                if available
                else "Listing models failed — check GEMINI_API_KEY and network."
            )
            + " Set GEMINI_CHAT_MODEL to one of those ids and restart."
        )
    _MODEL_CACHE[config.base_url] = chosen
    return chosen


@dataclasses.dataclass(frozen=True)
class LLMConfig:
    provider: str
    auth_key: str
    base_url: str
    model: str

    def describe(self) -> str:
        return f"{self.provider} ({self.model})"


_KEY_FOR_PROVIDER = {"gemini": "GEMINI_API_KEY", "deepseek": "DEEPSEEK_API_KEY"}


def _require_real_key(config: LLMConfig) -> LLMConfig:
    """Refuse to send a placeholder to a provider (it can only 401)."""
    if is_placeholder_secret(config.auth_key):
        other = "deepseek" if config.provider == "gemini" else "gemini"
        raise ConfigError(
            f"{_KEY_FOR_PROVIDER[config.provider]} is still the placeholder from "
            f".env.example, so {config.provider} cannot answer. Set the real key, "
            f"or set LLM_PROVIDER={other} to use the other provider. "
            "(A restart is required — the environment is read once at startup.)"
        )
    return config


def resolve_llm(settings: Settings | None = None) -> LLMConfig:
    """Return the chat provider to use, or raise with a fixable message."""
    settings = settings or get_settings()
    provider = settings.resolved_llm_provider()

    if provider == "gemini":
        config = LLMConfig(
            provider="gemini",
            auth_key=settings.gemini_api_key,
            base_url=settings.gemini_chat_base_url or GEMINI_CHAT_BASE_URL,
            model=settings.gemini_chat_model,
        )
        if config.model.strip().lower() in ("", "auto"):
            config = dataclasses.replace(config, model=_resolve_auto_model(config))
        return _require_real_key(config)                      # <-- changed

    if provider == "deepseek":
        return _require_real_key(                             # <-- changed
            LLMConfig(
                provider="deepseek",
                auth_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url or DEEPSEEK_BASE_URL,
                model=settings.deepseek_model,
            )
        )


    raise ConfigError(
        "No usable language-model key found. The app needs one chat model to "
        "write answers: set GEMINI_API_KEY (works for embeddings and answers, "
        "has a free tier) or DEEPSEEK_API_KEY. LLM_PROVIDER="
        f"{settings.llm_provider!r} is in effect."
    )


def build_adapter(config: LLMConfig) -> ai.openai.Adapter:
    """Inngest adapter for an OpenAI-compatible endpoint."""
    return ai.openai.Adapter(
        auth_key=config.auth_key,
        base_url=config.base_url,
        model=config.model,
    )


def uses_placeholder_key(config: LLMConfig) -> bool:
    return is_placeholder_secret(config.auth_key)

