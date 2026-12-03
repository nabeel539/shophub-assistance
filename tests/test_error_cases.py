"""Focused R8 error-handling tests using respx-mocked Store API HTTP transport."""

from __future__ import annotations

import httpx
import pytest
import respx

from src.orchestrator.app import create_app as create_chat_app
from src.orchestrator.config import OrchestratorConfig
from src.orders_agent.server import create_app as create_orders_app

TOKEN_A = "mock-token-merchant-a"


@pytest.fixture()
async def respx_chat_env():
    with respx.mock(assert_all_called=False) as mock:
        mock.route(host="orders-agent").pass_through()
        mock.route(host="chat-api").pass_through()
        mock.get("http://store-api/auth/me").mock(
            return_value=httpx.Response(
                200, json={"user": "alice@merchant-a.example", "merchant": "merchant_a"}
            )
        )

        async with httpx.AsyncClient(base_url="http://store-api") as store_http:
            orders_app = create_orders_app(
                store_api_url="http://store-api",
                agent_url="http://orders-agent",
                http_client=store_http,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=orders_app),
                base_url="http://orders-agent",
            ) as a2a_http:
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
                )
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=chat_app),
                    base_url="http://chat-api",
                ) as chat_http:
                    yield chat_http, mock


async def test_respx_store_api_legacy_status_false_handled_as_failure(respx_chat_env) -> None:
    chat_http, mock = respx_chat_env
    mock.get("http://store-api/orders/lookup").mock(
        return_value=httpx.Response(200, json={"status": False, "message": "Order not found"})
    )

    resp = await chat_http.post(
        "/chat",
        json={"message": "Look up order 9999"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert resp.status_code == 200
    assert "not found" in resp.json()["answer"].lower()


async def test_respx_store_api_timeout_handled_safely(respx_chat_env) -> None:
    chat_http, mock = respx_chat_env

    route = mock.get("http://store-api/orders").mock(side_effect=httpx.ReadTimeout("timed out"))
    timeout_resp = await chat_http.post(
        "/chat",
        json={"message": "List paid orders"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert route.called
    assert route.call_count == 1
    assert timeout_resp.status_code == 200
    answer = timeout_resp.json()["answer"]
    assert "store_api_unreachable" in answer
    assert "traceback" not in answer.lower()


async def test_respx_store_api_500_handled_safely(respx_chat_env) -> None:
    chat_http, mock = respx_chat_env

    route = mock.get("http://store-api/orders").mock(
        return_value=httpx.Response(
            500,
            json={"detail": f"DB error for alice@example.com +1-555-0140 Bearer {TOKEN_A}"},
        )
    )
    err_resp = await chat_http.post(
        "/chat",
        json={"message": "List paid orders"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert route.called
    assert route.call_count == 1
    assert err_resp.status_code == 200
    answer = err_resp.json()["answer"]
    assert "store_api_error" in answer
    assert "alice@example.com" not in answer
    assert "+1-555-0140" not in answer
    assert TOKEN_A not in answer


async def test_respx_store_api_malformed_json_does_not_crash(respx_chat_env) -> None:
    chat_http, mock = respx_chat_env
    mock.get("http://store-api/orders/lookup").mock(
        return_value=httpx.Response(200, text="<html>not-json</html>")
    )

    resp = await chat_http.post(
        "/chat",
        json={"message": "Look up order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert resp.status_code == 200
    assert "unable to complete" in resp.json()["answer"].lower()


async def test_a2a_subagent_unreachable_handled_safely() -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.route(host="chat-api").pass_through()
        mock.get("http://store-api/auth/me").mock(
            return_value=httpx.Response(
                200, json={"user": "alice@merchant-a.example", "merchant": "merchant_a"}
            )
        )
        mock.get("http://orders-agent/.well-known/agent-card.json").mock(
            side_effect=httpx.ConnectError("orders agent offline")
        )

        async with httpx.AsyncClient(base_url="http://store-api") as store_http, httpx.AsyncClient(
            base_url="http://orders-agent"
        ) as a2a_http:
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
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=chat_app),
                base_url="http://chat-api",
            ) as chat_http:
                resp = await chat_http.post(
                    "/chat",
                    json={"message": "Look up order 1042"},
                    headers={"Authorization": f"Bearer {TOKEN_A}"},
                )
                assert resp.status_code == 200
                assert "a2a_transport_error" in resp.json()["answer"]
