"""FastAPI Chat API with fail-closed auth, thread isolation, and HITL approval (R3, R4, R5)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, Header, HTTPException, status
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.orchestrator.a2a_client import OrdersA2AClient
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.graph import build_orchestrator_graph

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message: str
    thread_id: str | None = None


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    approved: bool
    proposal_id: str = Field(..., min_length=1)

    @field_validator("proposal_id")
    @classmethod
    def _validate_proposal_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("proposal_id must be a non-empty string")
        return stripped


class ChatResponse(BaseModel):
    thread_id: str
    merchant: str
    answer: str
    status: Literal["completed", "awaiting_approval", "failed"] = "completed"
    proposal: dict[str, Any] | None = None
    decision: Literal["approved", "rejected"] | None = None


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


def _graph_config(thread_id: str, auth_header: str, merchant: str) -> dict[str, Any]:
    return {
        "configurable": {
            "thread_id": thread_id,
            "auth_header": auth_header,
            "merchant": merchant,
        }
    }


def create_app(
    settings: OrchestratorConfig | None = None,
    store_http: httpx.AsyncClient | None = None,
    a2a_http: httpx.AsyncClient | None = None,
    model: BaseChatModel | None = None,
    checkpointer: Any = None,
) -> FastAPI:
    cfg = settings or OrchestratorConfig.from_env()
    resolved_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    def _init_runtime(target_app: FastAPI, s_http: httpx.AsyncClient, a_http: httpx.AsyncClient) -> None:
        target_app.state.store_http = s_http
        target_app.state.a2a_http = a_http
        target_app.state.a2a_client = OrdersA2AClient(
            orders_agent_url=cfg.orders_agent_url,
            http_client=a_http,
        )
        target_app.state.graph = build_orchestrator_graph(
            a2a_client=target_app.state.a2a_client,
            model=model,
            settings=cfg,
            checkpointer=resolved_checkpointer,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_store = httpx.AsyncClient(timeout=10.0) if store_http is None else None
        owned_a2a = httpx.AsyncClient(timeout=15.0) if a2a_http is None else None
        _init_runtime(app, store_http or owned_store, a2a_http or owned_a2a)  # type: ignore[arg-type]
        try:
            yield
        finally:
            if owned_a2a is not None:
                await owned_a2a.aclose()
            if owned_store is not None:
                await owned_store.aclose()

    app = FastAPI(title="ShopHub Orchestrator Chat API", version="0.1.0", lifespan=lifespan)
    app.state.threads = {}
    # Single-process per-thread locks and claimed proposal IDs prevent concurrent duplicate approvals.
    # Multi-worker deployments (Phase 6+) require DB-level row locking or optimistic versioning.
    app.state.thread_locks = {}
    app.state.claimed_proposals = set()

    if store_http is not None and a2a_http is not None:
        _init_runtime(app, store_http, a2a_http)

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
        if thread_record is not None and thread_record["merchant"] != caller.merchant:
            logger.warning(
                "cross_merchant_thread_access_blocked merchant=%s thread_id=%s",
                caller.merchant,
                thread_id,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied for this conversation",
            )

        run_cfg = _graph_config(thread_id, authorization or "", caller.merchant)
        thread_locks: dict[str, asyncio.Lock] = app.state.thread_locks
        lock = thread_locks.setdefault(thread_id, asyncio.Lock())
        if lock.locked():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another request is already in progress for this conversation",
            )

        async with lock:
            existing_state = await app.state.graph.aget_state(run_cfg)
            if existing_state.interrupts:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Conversation has a pending approval proposal; submit a decision first.",
                )

            result = await app.state.graph.ainvoke(
                {"messages": [HumanMessage(content=payload.message)]},
                config=run_cfg,
            )
            updated_state = await app.state.graph.aget_state(run_cfg)
            messages = list(updated_state.values.get("messages", result.get("messages", [])))
            threads[thread_id] = {
                "merchant": caller.merchant,
                "messages": messages,
            }

            interrupts = result.get("__interrupt__")
            if interrupts:
                proposal = interrupts[0].value
                logger.info("chat_turn_awaiting_approval merchant=%s thread_id=%s", caller.merchant, thread_id)
                return ChatResponse(
                    thread_id=thread_id,
                    merchant=caller.merchant,
                    status="awaiting_approval",
                    proposal=proposal,
                    answer=(
                        f"Approval required to {proposal['action']} order {proposal['order_id']} "
                        f"(${float(proposal['amount']):.2f}): {proposal['expected_change']}."
                    ),
                )

        answer = str(messages[-1].content) if messages else ""
        logger.info("chat_turn_completed merchant=%s thread_id=%s", caller.merchant, thread_id)
        return ChatResponse(
            thread_id=thread_id,
            merchant=caller.merchant,
            status="completed",
            answer=answer,
        )

    @app.post("/chat/{thread_id}/decision", response_model=ChatResponse)
    async def decide(
        thread_id: str,
        payload: DecisionRequest,
        authorization: str | None = Header(default=None),
    ) -> ChatResponse:
        caller = await authenticate_caller(
            auth_header=authorization,
            store_http=app.state.store_http,
            store_api_url=cfg.store_api_url,
        )

        threads: dict[str, dict[str, Any]] = app.state.threads
        thread_record = threads.get(thread_id)
        if thread_record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found",
            )
        if thread_record["merchant"] != caller.merchant:
            logger.warning(
                "cross_merchant_decision_blocked merchant=%s thread_id=%s",
                caller.merchant,
                thread_id,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied for this conversation",
            )

        run_cfg = _graph_config(thread_id, authorization or "", caller.merchant)
        thread_locks: dict[str, asyncio.Lock] = app.state.thread_locks
        lock = thread_locks.setdefault(thread_id, asyncio.Lock())
        if lock.locked():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An approval decision is already in progress for this conversation",
            )

        async with lock:
            state_snap = await app.state.graph.aget_state(run_cfg)
            if not state_snap.interrupts:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="No pending approval proposal for this conversation",
                )

            proposal = state_snap.interrupts[0].value
            if not isinstance(proposal, dict) or proposal.get("merchant") != caller.merchant:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Proposal does not belong to the authenticated merchant",
                )
            proposal_id = str(proposal.get("proposal_id") or "")
            if payload.proposal_id != proposal_id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Proposal ID does not match the pending proposal",
                )
            claimed: set[str] = app.state.claimed_proposals
            if proposal.get("status") != "pending" or proposal_id in claimed:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Proposal has already been claimed or resolved",
                )
            claimed.add(proposal_id)

            resolved = False
            try:
                result = await app.state.graph.ainvoke(
                    Command(
                        resume={
                            "approved": payload.approved,
                            "proposal_id": proposal_id,
                            "merchant": caller.merchant,
                        }
                    ),
                    config=run_cfg,
                )
                resolved = True
                updated_state = await app.state.graph.aget_state(run_cfg)
            except Exception as exc:
                if not resolved:
                    claimed.discard(proposal_id)
                logger.warning(
                    "chat_decision_execution_error merchant=%s thread_id=%s resolved=%s error_type=%s",
                    caller.merchant,
                    thread_id,
                    resolved,
                    type(exc).__name__,
                )
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Failed to process approval decision; please retry or inspect order status.",
                ) from exc

            messages = list(updated_state.values.get("messages", result.get("messages", [])))
            threads[thread_id] = {
                "merchant": caller.merchant,
                "messages": messages,
            }
            resolved_proposal = updated_state.values.get("last_proposal") or proposal

        answer = str(messages[-1].content) if messages else ""
        decision_label: Literal["approved", "rejected"] = (
            "approved" if payload.approved else "rejected"
        )
        proposal_status = str(resolved_proposal.get("status") or "")
        response_status: Literal["completed", "failed"] = (
            "failed" if proposal_status == "failed" else "completed"
        )
        logger.info(
            "chat_decision_completed merchant=%s thread_id=%s decision=%s proposal_status=%s",
            caller.merchant,
            thread_id,
            decision_label,
            proposal_status,
        )
        return ChatResponse(
            thread_id=thread_id,
            merchant=caller.merchant,
            status=response_status,
            proposal=resolved_proposal,
            decision=decision_label,
            answer=answer,
        )

    return app


app = create_app()
