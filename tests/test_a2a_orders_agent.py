"""Focused tests for R2 Orders A2A Sub-agent (a2a-sdk==1.4.0)."""

from __future__ import annotations

import ast
import inspect
from typing import Any
from uuid import uuid4

import httpx
import pytest
from google.protobuf.json_format import MessageToDict, ParseDict

from a2a.client import A2ACardResolver, ClientCallContext, ClientConfig, ClientFactory
from a2a.types import Message, Part, Role, SendMessageRequest

import src.orders_agent.server as orders_server
import src.orders_agent.tools as orders_tools
from src.orders_agent.server import create_app as create_orders_app
from src.store_api.app import create_app as create_store_app

TOKEN_A = "mock-token-merchant-a"
TOKEN_B = "mock-token-merchant-b"
TOKEN_UNBOUND = "mock-token-unbound"


async def _send_a2a_action(
    client: Any,
    action: str,
    args: dict[str, Any] | None = None,
    token: str | None = TOKEN_A,
) -> dict[str, Any]:
    part = ParseDict({"data": {"action": action, "args": args or {}}}, Part())
    req = SendMessageRequest(
        message=Message(
            message_id=str(uuid4()),
            role=Role.ROLE_USER,
            parts=[part],
        )
    )
    call_ctx = (
        ClientCallContext(service_parameters={"Authorization": f"Bearer {token}"})
        if token is not None
        else None
    )
    events = [event async for event in client.send_message(req, context=call_ctx)]
    assert len(events) == 1
    assert events[0].HasField("message")
    reply_part = events[0].message.parts[0]
    return MessageToDict(reply_part)["data"]


@pytest.fixture()
async def a2a_env():
    store_app = create_store_app()
    store_transport = httpx.ASGITransport(app=store_app)
    async with httpx.AsyncClient(transport=store_transport, base_url="http://store-api") as store_http:
        orders_app = create_orders_app(
            store_api_url="http://store-api",
            agent_url="http://orders-agent",
            http_client=store_http,
        )
        orders_transport = httpx.ASGITransport(app=orders_app)
        async with httpx.AsyncClient(
            transport=orders_transport, base_url="http://orders-agent"
        ) as a2a_http:
            resolver = A2ACardResolver(a2a_http, "http://orders-agent")
            card = await resolver.get_agent_card()
            a2a_client = ClientFactory(
                ClientConfig(httpx_client=a2a_http, streaming=False)
            ).create(card)
            yield a2a_client, card, a2a_http


def test_orders_agent_does_not_import_store_api() -> None:
    for mod in (orders_server, orders_tools):
        tree = ast.parse(inspect.getsource(mod))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all("store_api" not in alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert "store_api" not in (node.module or "")


async def test_agent_card_discovery(a2a_env) -> None:
    _, card, a2a_http = a2a_env
    raw_resp = await a2a_http.get("/.well-known/agent-card.json")
    assert raw_resp.status_code == 200

    assert card.name == "ShopHub Orders Agent"
    assert card.description
    assert card.supported_interfaces[0].url == "http://orders-agent/"
    assert card.supported_interfaces[0].protocol_binding == "JSONRPC"
    assert {s.id for s in card.skills} == {
        "list_orders",
        "lookup_order",
        "refund_order",
        "cancel_order",
    }
    assert "bearerAuth" in card.security_schemes


async def test_jsonrpc_list_and_lookup_with_legacy_envelope(a2a_env) -> None:
    client, _, _ = a2a_env

    paid_a = await _send_a2a_action(client, "list_orders", {"status": "PAID"}, token=TOKEN_A)
    assert paid_a["ok"] is True
    assert paid_a["orders"]
    assert all(o["merchant"] == "merchant_a" and o["status"] == "PAID" for o in paid_a["orders"])

    own = await _send_a2a_action(client, "lookup_order", {"id": "1042"}, token=TOKEN_A)
    assert own["ok"] is True
    assert own["status_code"] == 200
    assert own["order"]["id"] == "1042"
    assert own["legacy_response"]["status"] is True

    # Foreign and missing orders preserve HTTP 200 + status=false.
    foreign = await _send_a2a_action(client, "lookup_order", {"id": "2041"}, token=TOKEN_A)
    missing = await _send_a2a_action(client, "lookup_order", {"id": "9999"}, token=TOKEN_A)
    assert foreign["ok"] is False
    assert foreign["status_code"] == 200
    assert foreign["error"] == "order_not_found"
    assert foreign["legacy_response"] == {"status": False, "message": "Order not found"}
    assert missing["ok"] is False
    assert missing["status_code"] == 200
    assert missing["legacy_response"] == {"status": False, "message": "Order not found"}


async def test_bearer_token_forwarded_per_request_without_caching(a2a_env) -> None:
    client, _, _ = a2a_env

    # Alternating Merchant A -> Merchant B -> Merchant A on the same client/server.
    res_a1 = await _send_a2a_action(client, "lookup_order", {"id": "1042"}, token=TOKEN_A)
    res_b1 = await _send_a2a_action(client, "lookup_order", {"id": "2041"}, token=TOKEN_B)
    res_b_cross = await _send_a2a_action(client, "lookup_order", {"id": "1042"}, token=TOKEN_B)
    res_a2 = await _send_a2a_action(client, "lookup_order", {"id": "2041"}, token=TOKEN_A)

    assert res_a1["ok"] is True and res_a1["order"]["merchant"] == "merchant_a"
    assert res_b1["ok"] is True and res_b1["order"]["merchant"] == "merchant_b"
    assert res_b_cross["ok"] is False and res_b_cross["legacy_response"]["status"] is False
    assert res_a2["ok"] is False and res_a2["legacy_response"]["status"] is False

    # Missing token and unbound token fail closed.
    no_auth = await _send_a2a_action(client, "list_orders", {}, token=None)
    assert no_auth["ok"] is False and no_auth["status_code"] == 401

    unbound = await _send_a2a_action(client, "list_orders", {}, token=TOKEN_UNBOUND)
    assert unbound["ok"] is False and unbound["status_code"] == 403


async def test_refund_cancel_and_state_transition_errors(a2a_env) -> None:
    client, _, _ = a2a_env

    # Foreign refund/cancel returns 404.
    foreign_refund = await _send_a2a_action(client, "refund_order", {"id": "2041"}, token=TOKEN_A)
    assert foreign_refund["ok"] is False
    assert foreign_refund["status_code"] == 404
    assert foreign_refund["error"] == "order_not_found"

    # Invalid state transition (PLACED cannot be refunded) returns 409.
    invalid_refund = await _send_a2a_action(client, "refund_order", {"id": "1041"}, token=TOKEN_A)
    assert invalid_refund["ok"] is False
    assert invalid_refund["status_code"] == 409
    assert invalid_refund["error"] == "invalid_state_transition"

    # Valid cancel (PLACED -> CANCELLED) and valid refund (PAID -> REFUNDED).
    cancelled = await _send_a2a_action(client, "cancel_order", {"id": "1041"}, token=TOKEN_A)
    assert cancelled["ok"] is True
    assert cancelled["order"]["status"] == "CANCELLED"

    refunded = await _send_a2a_action(client, "refund_order", {"id": "1042"}, token=TOKEN_A)
    assert refunded["ok"] is True
    assert refunded["order"]["status"] == "REFUNDED"

    # Duplicate refund returns 409.
    repeat_refund = await _send_a2a_action(client, "refund_order", {"id": "1042"}, token=TOKEN_A)
    assert repeat_refund["ok"] is False
    assert repeat_refund["status_code"] == 409
