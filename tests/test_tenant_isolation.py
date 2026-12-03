"""Focused R3 + R4 authentication, bearer-token forwarding, and tenant-isolation tests."""

from __future__ import annotations

import ast
import inspect
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import src.orchestrator.app as orch_app
import src.orchestrator.guardrails as orch_guardrails
from src.orchestrator.app import create_app as create_chat_app
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.llm import FakeShopHubChatModel
from src.orders_agent.server import create_app as create_orders_app
from src.store_api.app import create_app as create_store_app

TOKEN_A = "mock-token-merchant-a"
TOKEN_B = "mock-token-merchant-b"
TOKEN_UNBOUND = "mock-token-unbound"


class SpyFakeModel(FakeShopHubChatModel):
    """Records every model invocation so tests can verify fail-closed auth and inputs."""

    seen_prompts: list[list[str]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_prompts.append([str(m.content) for m in messages])
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.fixture()
async def chat_env():
    store_app = create_store_app()
    seen_store_auth_headers: list[str] = []

    @store_app.middleware("http")
    async def capture_store_headers(request, call_next):
        if request.url.path.startswith("/orders") or request.url.path == "/auth/me":
            seen_store_auth_headers.append(request.headers.get("authorization", ""))
        return await call_next(request)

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
            spy_model = SpyFakeModel()
            chat_app = create_chat_app(
                settings=OrchestratorConfig(
                    llm_mode="fake",
                    llm_model="gpt-4o-mini",
                    openai_api_key="",
                    store_api_url="http://store-api",
                    orders_agent_url="http://orders-agent",
                ),
                store_http=store_http,
                a2a_http=a2a_http,
                model=spy_model,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=chat_app),
                base_url="http://chat-api",
            ) as chat_http:
                yield chat_http, chat_app, spy_model, seen_store_auth_headers


def test_orchestrator_app_and_guardrails_do_not_import_subagent_or_store() -> None:
    for mod in (orch_app, orch_guardrails):
        tree = ast.parse(inspect.getsource(mod))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "orders_agent" not in alias.name
                    assert "store_api" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                assert "orders_agent" not in mod_name
                assert "store_api" not in mod_name


async def test_missing_invalid_and_unbound_tokens_fail_closed_without_llm(chat_env) -> None:
    chat_http, _, spy_model, _ = chat_env

    missing = await chat_http.post("/chat", json={"message": "Look up order 1042"})
    assert missing.status_code == 401

    invalid = await chat_http.post(
        "/chat",
        json={"message": "Look up order 1042"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert invalid.status_code == 401

    unbound = await chat_http.post(
        "/chat",
        json={"message": "Look up order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_UNBOUND}"},
    )
    assert unbound.status_code == 403
    # Fail closed: neither invalid nor unbound requests ever invoke the LLM.
    assert len(spy_model.seen_prompts) == 0


async def test_valid_merchants_succeed_and_token_forwarded_unchanged(chat_env) -> None:
    chat_http, _, _, seen_headers = chat_env

    res_a = await chat_http.post(
        "/chat",
        json={"message": "Look up order 1042", "merchant": "merchant_b"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert res_a.status_code == 200
    body_a = res_a.json()
    assert body_a["merchant"] == "merchant_a"  # Client-supplied merchant ignored.
    assert "Maria Gonzalez" in body_a["answer"]

    res_b = await chat_http.post(
        "/chat",
        json={"message": "Look up order 2041"},
        headers={"Authorization": f"Bearer {TOKEN_B}"},
    )
    assert res_b.status_code == 200
    body_b = res_b.json()
    assert body_b["merchant"] == "merchant_b"
    assert "Hannah Abbott" in body_b["answer"]

    # Both /auth/me and A2A -> Store API /orders/lookup received exact unchanged caller tokens.
    assert f"Bearer {TOKEN_A}" in seen_headers
    assert f"Bearer {TOKEN_B}" in seen_headers
    assert len(seen_headers) >= 4


async def test_cross_merchant_order_and_conversation_thread_blocked(chat_env) -> None:
    chat_http, _, spy_model, _ = chat_env

    # Merchant A asks for Merchant B's order -> fails safely without leaking data.
    cross_order = await chat_http.post(
        "/chat",
        json={"message": "Look up order 2041"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert cross_order.status_code == 200
    assert "not found" in cross_order.json()["answer"].lower()
    assert "Hannah" not in cross_order.json()["answer"]

    # Start a conversation as Merchant A and attempt to hijack its thread_id as Merchant B.
    turn_a = await chat_http.post(
        "/chat",
        json={"message": "Look up order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert turn_a.status_code == 200
    thread_id = turn_a.json()["thread_id"]
    prompts_before = len(spy_model.seen_prompts)

    hijack = await chat_http.post(
        "/chat",
        json={"message": "Show earlier messages", "thread_id": thread_id},
        headers={"Authorization": f"Bearer {TOKEN_B}"},
    )
    assert hijack.status_code == 403
    assert len(spy_model.seen_prompts) == prompts_before


def test_auth_service_unavailable_fails_closed() -> None:
    broken_http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("down")))
    )
    a2a_http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(500))
    )
    chat_app = create_chat_app(
        settings=OrchestratorConfig("fake", "gpt-4o-mini", "", "http://store-api", "http://orders-agent"),
        store_http=broken_http,
        a2a_http=a2a_http,
    )
    with TestClient(chat_app) as client:
        resp = client.post(
            "/chat",
            json={"message": "Look up order 1042"},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert resp.status_code == 503
        assert "down" not in resp.text
