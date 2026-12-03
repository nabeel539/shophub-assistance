"""Environment-based configuration for the Orchestrator."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class OrchestratorConfig:
    llm_mode: str
    llm_model: str
    openai_api_key: str
    store_api_url: str
    orders_agent_url: str
    checkpoint_uri: str = "sqlite:///./data/checkpoints.db"

    @classmethod
    def from_env(cls) -> OrchestratorConfig:
        return cls(
            llm_mode=os.getenv("LLM_MODE", "fake").strip().lower(),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            store_api_url=os.getenv("STORE_API_URL", "http://127.0.0.1:8001").strip(),
            orders_agent_url=os.getenv("ORDERS_AGENT_URL", "http://127.0.0.1:8002").strip(),
            checkpoint_uri=os.getenv("CHECKPOINT_URI", "sqlite:///./data/checkpoints.db").strip(),
        )
