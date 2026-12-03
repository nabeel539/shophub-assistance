"""Orders Domain Sub-agent exposed via Google A2A JSON-RPC 2.0 (a2a-sdk==1.4.0)."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI
from google.protobuf.json_format import MessageToDict, ParseDict

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    DefaultServerCallContextBuilder,
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    Message,
    Part,
    Role,
    SecurityRequirement,
    SecurityScheme,
    StringList,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
)
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT, TransportProtocol

from src.orders_agent.tools import execute_order_action


def build_agent_card(agent_url: str) -> AgentCard:
    rpc_endpoint = f"{agent_url.rstrip('/')}/"
    return AgentCard(
        name="ShopHub Orders Agent",
        description=(
            "Merchant-scoped domain agent for listing, looking up, refunding, "
            "and cancelling ShopHub orders."
        ),
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=["application/json", "text/plain"],
        default_output_modes=["application/json", "text/plain"],
        supported_interfaces=[
            AgentInterface(
                url=rpc_endpoint,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        security_schemes={
            "bearerAuth": SecurityScheme(
                http_auth_security_scheme=HTTPAuthSecurityScheme(
                    scheme="Bearer",
                    description="Caller bearer token forwarded unchanged to the Store API.",
                )
            )
        },
        security_requirements=[SecurityRequirement(schemes={"bearerAuth": StringList()})],
        skills=[
            AgentSkill(
                id="list_orders",
                name="List Orders",
                description="List orders for the authenticated merchant, optionally filtered by status.",
                tags=["orders", "read"],
                examples=['{"action": "list_orders", "args": {"status": "PAID"}}'],
            ),
            AgentSkill(
                id="lookup_order",
                name="Lookup Order",
                description="Look up a single order by id (preserves legacy 200 + status=false behavior).",
                tags=["orders", "read"],
                examples=['{"action": "lookup_order", "args": {"id": "1042"}}'],
            ),
            AgentSkill(
                id="refund_order",
                name="Refund Order",
                description="Refund an eligible order belonging to the authenticated merchant.",
                tags=["orders", "write"],
                examples=['{"action": "refund_order", "args": {"id": "1042"}}'],
            ),
            AgentSkill(
                id="cancel_order",
                name="Cancel Order",
                description="Cancel an eligible order belonging to the authenticated merchant.",
                tags=["orders", "write"],
                examples=['{"action": "cancel_order", "args": {"id": "1041"}}'],
            ),
        ],
    )


def _extract_auth_header(context: RequestContext) -> str | None:
    headers = context.call_context.state.get("headers") or {}
    for key, value in headers.items():
        if str(key).lower() == "authorization":
            return str(value)
    return None


def _parse_action_payload(context: RequestContext) -> dict[str, Any]:
    if context.message is None or not context.message.parts:
        raise ValueError("Request message contains no parts")

    for part in context.message.parts:
        part_dict = MessageToDict(part)
        if "data" in part_dict and isinstance(part_dict["data"], dict):
            return part_dict["data"]
        if part.text:
            parsed = json.loads(part.text)
            if isinstance(parsed, dict):
                return parsed

    raise ValueError("Expected JSON object with 'action' and optional 'args'")


class OrdersAgentExecutor(AgentExecutor):
    def __init__(self, store_api_url: str, app: FastAPI) -> None:
        self._store_api_url = store_api_url
        self._app = app

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        auth_header = _extract_auth_header(context)
        try:
            payload = _parse_action_payload(context)
            action = str(payload.get("action") or "").strip()
            args = payload.get("args") or {}
            if not action:
                raise ValueError("Missing 'action' field")
            if not isinstance(args, dict):
                raise ValueError("'args' must be an object")
        except (ValueError, json.JSONDecodeError) as exc:
            result: dict[str, Any] = {
                "ok": False,
                "status_code": 400,
                "error": "invalid_request",
                "message": str(exc),
            }
        else:
            http_client: httpx.AsyncClient = self._app.state.http_client
            result = await execute_order_action(
                http_client=http_client,
                store_api_url=self._store_api_url,
                auth_header=auth_header,
                action=action,
                args=args,
            )

        reply = Message(
            message_id=str(uuid4()),
            role=Role.ROLE_AGENT,
            parts=[ParseDict({"data": result}, Part())],
        )
        await event_queue.enqueue_event(reply)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id or "",
                context_id=context.context_id or "",
                status=TaskStatus(state=TaskState.TASK_STATE_CANCELED),
            )
        )


def create_app(
    store_api_url: str | None = None,
    agent_url: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    resolved_store_url = store_api_url or os.getenv("STORE_API_URL", "http://127.0.0.1:8001")
    resolved_agent_url = agent_url or os.getenv("ORDERS_AGENT_URL", "http://127.0.0.1:8002")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if http_client is not None:
            app.state.http_client = http_client
            yield
            return
        async with httpx.AsyncClient(timeout=15.0) as client:
            app.state.http_client = client
            yield

    app = FastAPI(title="ShopHub Orders A2A Sub-agent", version="0.1.0", lifespan=lifespan)
    if http_client is not None:
        app.state.http_client = http_client

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    agent_card = build_agent_card(resolved_agent_url)
    executor = OrdersAgentExecutor(store_api_url=resolved_store_url, app=app)
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(agent_card),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler=request_handler,
            rpc_url="/",
            context_builder=DefaultServerCallContextBuilder(),
        ),
    )
    return app


app = create_app()
