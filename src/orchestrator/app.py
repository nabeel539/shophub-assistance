"""FastAPI Chat API with fail-closed /auth/me authentication and thread-merchant binding (R3, R4)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException, status
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ConfigDict

from src.orchestrator.a2a_client import OrdersA2AClient
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.graph import build_orchestrator_graph, run_orchestrator_turn

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message: str
    thread_id: str | None = None


class ChatResponse(BaseModel):
    thread_id: str
    merchant: str
    answer: str


@dataclass(frozen=True)
class AuthenticatedCaller:
    user: str
    merchant: str


def _has_bearer_prefix(auth_header: str | None) -> bool:
    if not auth_header:
        return False
    parts = auth_header.strip().split(None, 1)
    return len(parts) == 2 and parts[0].lower() == "bearer" and bool(parts[1].strip())


async def authenticate_caller(
    auth_header: str | None,
    store_http: httpx.AsyncClient,
    store_api_url: str,
) -> AuthenticatedCaller:
    """Validate bearer token via Store API /auth/me and fail closed when merchant is missing."""
    if not _has_bearer_prefix(auth_header):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid bearer token",
        )

    try:
        resp = await store_http.get(
            f"{store_api_url.rstrip('/')}/auth/me",
            headers={"Authorization": auth_header},  # type: ignore[dict-item]
        )
    except httpx.HTTPError as exc:
        logger.warning("auth_me_request_failed error_type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service unavailable",
        ) from exc

    if resp.status_code == 401:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token",
        )
    if resp.status_code != 200:
        logger.warning("auth_me_unexpected_status status_code=%s", resp.status_code)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication check failed",
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Invalid authentication response",
        ) from exc

    merchant = payload.get("merchant") if isinstance(payload, dict) else None
    user = payload.get("user") if isinstance(payload, dict) else None
    if not isinstance(merchant, str) or not merchant.strip():
        # Fail closed: valid tokens without a merchant association are rejected before LLM/A2A.
        logger.info("auth_rejected_unbound_token")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token is not scoped to a merchant",
        )

    return AuthenticatedCaller(user=str(user or "staff"), merchant=merchant.strip())


def create_app(
    settings: OrchestratorConfig | None = None,
    store_http: httpx.AsyncClient | None = None,
    a2a_http: httpx.AsyncClient | None = None,
    model: BaseChatModel | None = None,
) -> FastAPI:
    cfg = settings or OrchestratorConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_store: httpx.AsyncClient | None = None
        owned_a2a: httpx.AsyncClient | None = None
        if store_http is None:
            owned_store = httpx.AsyncClient(timeout=10.0)
            app.state.store_http = owned_store
        else:
            app.state.store_http = store_http

        if a2a_http is None:
            owned_a2a = httpx.AsyncClient(timeout=15.0)
            app.state.a2a_http = owned_a2a
        else:
            app.state.a2a_http = a2a_http

        a2a_client = OrdersA2AClient(
            orders_agent_url=cfg.orders_agent_url,
            http_client=app.state.a2a_http,
        )
        app.state.a2a_client = a2a_client
        app.state.graph = build_orchestrator_graph(
            a2a_client=a2a_client,
            model=model,
            settings=cfg,
        )
        try:
            yield
        finally:
            if owned_a2a is not None:
                await owned_a2a.aclose()
            if owned_store is not None:
                await owned_store.aclose()

    app = FastAPI(title="ShopHub Orchestrator Chat API", version="0.1.0", lifespan=lifespan)
    app.state.threads = {}

    if store_http is not None and a2a_http is not None:
        app.state.store_http = store_http
        app.state.a2a_http = a2a_http
        app.state.a2a_client = OrdersA2AClient(
            orders_agent_url=cfg.orders_agent_url,
            http_client=a2a_http,
        )
        app.state.graph = build_orchestrator_graph(
            a2a_client=app.state.a2a_client,
            model=model,
            settings=cfg,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        authorization: str | None = Header(default=None),
    ) -> ChatResponse:
        caller = await authenticate_caller(
            auth_header=authorization,
            store_http=app.state.store_http,
            store_api_url=cfg.store_api_url,
        )

        thread_id = (payload.thread_id or "").strip() or str(uuid4())
        threads: dict[str, dict[str, Any]] = app.state.threads
        thread_record = threads.get(thread_id)
        if thread_record is not None:
            if thread_record["merchant"] != caller.merchant:
                logger.warning(
                    "cross_merchant_thread_access_blocked merchant=%s thread_id=%s",
                    caller.merchant,
                    thread_id,
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied for this conversation",
                )
            history = list(thread_record["messages"])
        else:
            history = []

        result = await run_orchestrator_turn(
            app.state.graph,
            payload.message,
            authorization or "",
            merchant=caller.merchant,
            history=history,
        )
        threads[thread_id] = {
            "merchant": caller.merchant,
            "messages": result["messages"],
        }
        logger.info("chat_turn_completed merchant=%s thread_id=%s", caller.merchant, thread_id)
        return ChatResponse(
            thread_id=thread_id,
            merchant=caller.merchant,
            answer=result["answer"],
        )

    return app


app = create_app()
