"""Shared pytest configuration ensuring offline fake-LLM execution with zero API keys."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _force_offline_fake_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_MODE", "fake")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
