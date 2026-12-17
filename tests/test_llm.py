"""Chat-provider selection: a Gemini-only setup must be valid."""

from __future__ import annotations

import dataclasses

import pytest

from config import ConfigError, get_settings
from llm import build_adapter, resolve_llm

GEMINI_PLACEHOLDER = "your-gemini-api-key-here"
DEEPSEEK_PLACEHOLDER = "your-deepseek-api-key-here"


def _settings(**overrides):
    return dataclasses.replace(get_settings(), **overrides)


def test_auto_prefers_gemini_when_both_keys_exist():
    config = resolve_llm(
        _settings(
            llm_provider="auto",
            gemini_api_key="AIza-real",
            deepseek_api_key="sk-real",
        )
    )
    assert config.provider == "gemini"
    assert config.base_url.startswith("https://generativelanguage.googleapis.com")


def test_gemini_only_setup_is_valid():
    config = resolve_llm(
        _settings(
            llm_provider="auto",
            gemini_api_key="AIza-real",
            deepseek_api_key=DEEPSEEK_PLACEHOLDER,
        )
    )
    assert config.provider == "gemini"
    assert config.auth_key == "AIza-real"


def test_falls_back_to_deepseek_without_a_gemini_key():
    config = resolve_llm(
        _settings(
            llm_provider="auto",
            gemini_api_key=GEMINI_PLACEHOLDER,
            deepseek_api_key="sk-real",
        )
    )
    assert config.provider == "deepseek"
    assert config.base_url.startswith("https://api.deepseek.com")


def test_explicit_provider_wins():
    config = resolve_llm(
        _settings(
            llm_provider="deepseek",
            gemini_api_key="AIza-real",
            deepseek_api_key="sk-real",
        )
    )
    assert config.provider == "deepseek"


def test_no_usable_key_raises_actionable_error():
    with pytest.raises(ConfigError) as excinfo:
        resolve_llm(
            _settings(
                llm_provider="auto",
                gemini_api_key=GEMINI_PLACEHOLDER,
                deepseek_api_key=DEEPSEEK_PLACEHOLDER,
            )
        )
    assert "GEMINI_API_KEY" in str(excinfo.value)


def test_deepseek_is_only_required_when_selected():
    gemini_only = _settings(
        llm_provider="auto", gemini_api_key="AIza-real", deepseek_api_key=""
    )
    assert gemini_only.required_keys == ["GEMINI_API_KEY"]
    gemini_only.require_keys()  # must not raise

    forced = _settings(
        llm_provider="deepseek", gemini_api_key="AIza-real", deepseek_api_key=""
    )
    assert forced.required_keys == ["GEMINI_API_KEY", "DEEPSEEK_API_KEY"]


def test_adapter_targets_the_openai_compatible_url():
    adapter = build_adapter(
        resolve_llm(_settings(llm_provider="gemini", gemini_api_key="AIza-real"))
    )
    assert adapter.url_infer() == (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert adapter.auth_key() == "AIza-real"
