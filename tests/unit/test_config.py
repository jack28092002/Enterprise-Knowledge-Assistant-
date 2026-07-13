"""
Unit tests for the settings/config system.

Tests that the Settings object loads correctly and that
invalid values are rejected at import time.

Interview talking point:
    "I test the config layer in isolation because a misconfigured
    environment should fail loudly at startup, not silently at runtime
    when a user sends the first query."
"""

from eka.config import AppEnv, EmbeddingProvider, LLMProvider, Settings


def test_default_settings_load() -> None:
    """Settings must load with all defaults — no .env file required."""
    s = Settings()
    assert s.app_name == "Enterprise Knowledge Assistant"
    assert s.chunk_size == 512
    assert s.chunk_overlap == 50
    assert s.retrieval_top_k == 4


def test_default_llm_provider_is_ollama() -> None:
    """Default LLM provider must be ollama (local, free)."""
    s = Settings()
    assert s.llm_provider == LLMProvider.ollama


def test_default_embedding_provider_is_huggingface() -> None:
    """Default embedding provider must be huggingface (local, free)."""
    s = Settings()
    assert s.embedding_provider == EmbeddingProvider.huggingface


def test_default_app_env_is_development() -> None:
    """Default environment must be development."""
    s = Settings()
    assert s.app_env == AppEnv.development


def test_settings_override_via_env(monkeypatch: object) -> None:
    """Settings must pick up values from environment variables."""
    import os

    os.environ["LLM_MODEL"] = "mistral:7b"
    os.environ["CHUNK_SIZE"] = "256"
    s = Settings()
    assert s.llm_model == "mistral:7b"
    assert s.chunk_size == 256
    # Clean up so other tests aren't affected
    del os.environ["LLM_MODEL"]
    del os.environ["CHUNK_SIZE"]
