"""FastAPI Chat API with fail-closed auth, HITL approval, SSE streaming, and persistence (R3-R7)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request, Security, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.orchestrator.a2a_client import OrdersA2AClient
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.graph import RequestContext, build_orchestrator_graph, open_checkpointer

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
        logger.info("auth_rejected_unbound_token")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token is not scoped to a merchant",
        )

    return AuthenticatedCaller(user=str(user or "staff"), merchant=merchant.strip())


def _graph_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _load_thread_snapshot(
    app: FastAPI, thread_id: str, run_cfg: dict[str, Any]
) -> tuple[str | None, Any]:
    """Read thread ownership from persisted checkpoint state (with in-memory fallback)."""
    snap = await app.state.graph.aget_state(run_cfg)
    owner = snap.values.get("merchant") if snap and snap.values else None
    if owner is None:
        in_mem = app.state.threads.get(thread_id)
        if in_mem is not None:
            owner = in_mem.get("merchant")
    return (str(owner) if owner else None), snap


def create_app(
    settings: OrchestratorConfig | None = None,
    store_http: httpx.AsyncClient | None = None,
    a2a_http: httpx.AsyncClient | None = None,
    model: BaseChatModel | None = None,
    checkpointer: Any = None,
) -> FastAPI:
    cfg = settings or OrchestratorConfig.from_env()

    def _init_runtime(
        target_app: FastAPI,
        s_http: httpx.AsyncClient,
        a_http: httpx.AsyncClient,
        saver: Any,
    ) -> None:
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
            checkpointer=saver,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            s_http = (
                store_http
                if store_http is not None
                else await stack.enter_async_context(httpx.AsyncClient(timeout=10.0))
            )
            a_http = (
                a2a_http
                if a2a_http is not None
                else await stack.enter_async_context(httpx.AsyncClient(timeout=15.0))
            )
            saver = (
                checkpointer
                if checkpointer is not None
                else await stack.enter_async_context(open_checkpointer(cfg.checkpoint_uri))
            )
            _init_runtime(app, s_http, a_http, saver)
            yield

    app = FastAPI(title="ShopHub Orchestrator Chat API", version="0.1.0", lifespan=lifespan)
    bearer_scheme = HTTPBearer(auto_error=False)
    app.state.threads = {}
    app.state.thread_locks = {}
    app.state.claimed_proposals = set()

    # Eager fallback for in-process ASGI tests that do not invoke ASGI lifespan.
    if store_http is not None and a2a_http is not None:
        _init_runtime(app, store_http, a2a_http, checkpointer if checkpointer is not None else MemorySaver())

    def _acquire_thread_lock(thread_id: str) -> asyncio.Lock:
        thread_locks: dict[str, asyncio.Lock] = app.state.thread_locks
        lock = thread_locks.setdefault(thread_id, asyncio.Lock())
        if lock.locked():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another request is already in progress for this conversation",
            )
        return lock

    async def _prepare_chat_turn(
        payload: ChatRequest, authorization: str | None
    ) -> tuple[AuthenticatedCaller, str, dict[str, Any], RequestContext, asyncio.Lock]:
        caller = await authenticate_caller(
            auth_header=authorization,
            store_http=app.state.store_http,
            store_api_url=cfg.store_api_url,
        )
        thread_id = (payload.thread_id or "").strip() or str(uuid4())
        run_cfg = _graph_config(thread_id)
        run_ctx = RequestContext(auth_header=authorization or "", merchant=caller.merchant)
        lock = _acquire_thread_lock(thread_id)
        await lock.acquire()
        try:
            owner, existing_state = await _load_thread_snapshot(app, thread_id, run_cfg)
            if owner is not None and owner != caller.merchant:
                logger.warning(
                    "cross_merchant_thread_access_blocked merchant=%s thread_id=%s",
                    caller.merchant,
                    thread_id,
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied for this conversation",
                )
            if existing_state and existing_state.interrupts:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Conversation has a pending approval proposal; submit a decision first.",
                )
        except Exception:
            lock.release()
            raise
        return caller, thread_id, run_cfg, run_ctx, lock

    async def _prepare_decision(
        thread_id: str, payload: DecisionRequest, authorization: str | None
    ) -> tuple[AuthenticatedCaller, dict[str, Any], RequestContext, dict[str, Any], str, asyncio.Lock]:
        caller = await authenticate_caller(
            auth_header=authorization,
            store_http=app.state.store_http,
            store_api_url=cfg.store_api_url,
        )
        run_cfg = _graph_config(thread_id)
        run_ctx = RequestContext(auth_header=authorization or "", merchant=caller.merchant)
        lock = _acquire_thread_lock(thread_id)
        await lock.acquire()
        try:
            owner, state_snap = await _load_thread_snapshot(app, thread_id, run_cfg)
            if owner is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Conversation not found",
                )
            if owner != caller.merchant:
                logger.warning(
                    "cross_merchant_decision_blocked merchant=%s thread_id=%s",
                    caller.merchant,
                    thread_id,
                )
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Access denied for this conversation",
                )
            if not state_snap or not state_snap.interrupts:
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
            persisted_resolved = set(state_snap.values.get("resolved_proposal_ids") or [])
            if (
                proposal.get("status") != "pending"
                or proposal_id in claimed
                or proposal_id in persisted_resolved
            ):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Proposal has already been claimed or resolved",
                )
            claimed.add(proposal_id)
        except Exception:
            lock.release()
            raise
        return caller, run_cfg, run_ctx, proposal, proposal_id, lock

    async def _stream_graph_run(
        graph_input: Any,
        run_cfg: dict[str, Any],
        run_ctx: RequestContext,
        thread_id: str,
        caller: AuthenticatedCaller,
        lock: asyncio.Lock,
        *,
        claim_id: str | None = None,
        fallback_proposal: dict[str, Any] | None = None,
        decision_label: Literal["approved", "rejected"] | None = None,
    ) -> AsyncIterator[str]:
        resolved = False
        try:
            async for mode, item in app.state.graph.astream(
                graph_input,
                config=run_cfg,
                context=run_ctx,
                stream_mode=["custom", "messages", "updates"],
            ):
                if mode == "custom" and isinstance(item, dict):
                    evt_name = str(item.get("event") or "status")
                    evt_data = {k: v for k, v in item.items() if k != "event"}
                    yield _format_sse(evt_name, evt_data)
                elif mode == "messages" and isinstance(item, tuple) and len(item) == 2:
                    msg_chunk, metadata = item
                    if (
                        isinstance(msg_chunk, AIMessageChunk)
                        and isinstance(msg_chunk.content, str)
                        and msg_chunk.content
                        and isinstance(metadata, dict)
                        and metadata.get("langgraph_node") == "agent"
                    ):
                        yield _format_sse("token", {"text": msg_chunk.content})
                elif mode == "updates" and isinstance(item, dict) and "__interrupt__" in item:
                    interrupts = item["__interrupt__"]
                    if interrupts:
                        yield _format_sse("proposal", {"proposal": interrupts[0].value})

            resolved = True
            updated_state = await app.state.graph.aget_state(run_cfg)
            messages = list(updated_state.values.get("messages", []))
            app.state.threads[thread_id] = {
                "merchant": caller.merchant,
                "messages": messages,
            }

            if updated_state.interrupts:
                proposal = updated_state.interrupts[0].value
                answer = (
                    f"Approval required to {proposal['action']} order {proposal['order_id']} "
                    f"(${float(proposal['amount']):.2f}): {proposal['expected_change']}."
                )
                yield _format_sse(
                    "done",
                    {
                        "thread_id": thread_id,
                        "merchant": caller.merchant,
                        "status": "awaiting_approval",
                        "proposal": proposal,
                        "answer": answer,
                    },
                )
                return

            answer = str(messages[-1].content) if messages else ""
            done_payload: dict[str, Any] = {
                "thread_id": thread_id,
                "merchant": caller.merchant,
                "status": "completed",
                "answer": answer,
            }
            if decision_label is not None:
                resolved_proposal = updated_state.values.get("last_proposal") or fallback_proposal
                proposal_status = str((resolved_proposal or {}).get("status") or "")
                done_payload["status"] = "failed" if proposal_status == "failed" else "completed"
                done_payload["proposal"] = resolved_proposal
                done_payload["decision"] = decision_label
            yield _format_sse("done", done_payload)
        except Exception as exc:
            if claim_id and not resolved:
                app.state.claimed_proposals.discard(claim_id)
            logger.warning(
                "chat_stream_error merchant=%s thread_id=%s resolved=%s error_type=%s",
                caller.merchant,
                thread_id,
                resolved,
                type(exc).__name__,
            )
            yield _format_sse(
                "error",
                {"error": "stream_execution_failed", "message": "Request failed while streaming response."},
            )
        finally:
            lock.release()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        request: Request,
        _credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    ) -> ChatResponse:
        authorization = request.headers.get("authorization")
        caller, thread_id, run_cfg, run_ctx, lock = await _prepare_chat_turn(payload, authorization)
        try:
            result = await app.state.graph.ainvoke(
                {"messages": [HumanMessage(content=payload.message)], "merchant": caller.merchant},
                config=run_cfg,
                context=run_ctx,
            )
            updated_state = await app.state.graph.aget_state(run_cfg)
            messages = list(updated_state.values.get("messages", result.get("messages", [])))
            app.state.threads[thread_id] = {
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
        finally:
            lock.release()

    @app.post("/chat/stream")
    async def chat_stream(
        payload: ChatRequest,
        request: Request,
        _credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    ) -> StreamingResponse:
        authorization = request.headers.get("authorization")
        caller, thread_id, run_cfg, run_ctx, lock = await _prepare_chat_turn(payload, authorization)
        return StreamingResponse(
            _stream_graph_run(
                {"messages": [HumanMessage(content=payload.message)], "merchant": caller.merchant},
                run_cfg,
                run_ctx,
                thread_id,
                caller,
                lock,
            ),
            media_type="text/event-stream",
        )

    @app.post("/chat/{thread_id}/decision", response_model=ChatResponse)
    async def decide(
        thread_id: str,
        payload: DecisionRequest,
        request: Request,
        _credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    ) -> ChatResponse:
        authorization = request.headers.get("authorization")
        caller, run_cfg, run_ctx, proposal, proposal_id, lock = await _prepare_decision(
            thread_id, payload, authorization
        )
        claimed: set[str] = app.state.claimed_proposals
        resolved = False
        try:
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
                    context=run_ctx,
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
            app.state.threads[thread_id] = {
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
        finally:
            lock.release()

    @app.post("/chat/{thread_id}/decision/stream")
    async def decide_stream(
        thread_id: str,
        payload: DecisionRequest,
        request: Request,
        _credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
    ) -> StreamingResponse:
        authorization = request.headers.get("authorization")
        caller, run_cfg, run_ctx, proposal, proposal_id, lock = await _prepare_decision(
            thread_id, payload, authorization
        )
        decision_label: Literal["approved", "rejected"] = (
            "approved" if payload.approved else "rejected"
        )
        return StreamingResponse(
            _stream_graph_run(
                Command(
                    resume={
                        "approved": payload.approved,
                        "proposal_id": proposal_id,
                        "merchant": caller.merchant,
                    }
                ),
                run_cfg,
                run_ctx,
                thread_id,
                caller,
                lock,
                claim_id=proposal_id,
                fallback_proposal=proposal,
                decision_label=decision_label,
            ),
            media_type="text/event-stream",
        )

    return app


app = create_app()
