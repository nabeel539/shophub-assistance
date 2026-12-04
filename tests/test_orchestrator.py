"""Focused tests for R1 LangGraph Orchestrator and A2A integration."""

from __future__ import annotations

import ast
import inspect

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage

import src.orchestrator.a2a_client as orch_a2a
import src.orchestrator.config as orch_config
import src.orchestrator.graph as orch_graph
import src.orchestrator.llm as orch_llm
from src.orchestrator.a2a_client import OrdersA2AClient
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.graph import build_orchestrator_graph, run_orchestrator_turn
from src.orchestrator.llm import FakeShopHubChatModel, get_chat_model
from src.orders_agent.server import create_app as create_orders_app
from src.store_api.app import create_app as create_store_app

TOKEN_A = "Bearer mock-token-merchant-a"
TOKEN_B = "Bearer mock-token-merchant-b"


@pytest.fixture()
async def orchestrator_env():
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
            a2a_client = OrdersA2AClient(
                orders_agent_url="http://orders-agent",
                http_client=a2a_http,
            )
            graph = build_orchestrator_graph(
                a2a_client=a2a_client,
                settings=OrchestratorConfig(
                    llm_mode="fake",
                    llm_model="gpt-4o-mini",
                    openai_api_key="",
                    store_api_url="http://store-api",
                    orders_agent_url="http://orders-agent",
                ),
            )
            yield graph, a2a_client


def test_orchestrator_does_not_import_orders_agent_or_store_api() -> None:
    for mod in (orch_config, orch_a2a, orch_llm, orch_graph):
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


def test_llm_factory_modes() -> None:
    fake_model = get_chat_model(
        OrchestratorConfig("fake", "gpt-4o-mini", "", "http://s", "http://o")
    )
    assert isinstance(fake_model, FakeShopHubChatModel)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        get_chat_model(
            OrchestratorConfig("real", "gpt-4o-mini", "", "http://s", "http://o")
        )

    real_model = get_chat_model(
        OrchestratorConfig("real", "gpt-4o-mini", "dummy-key-for-init-only", "http://s", "http://o")
    )
    assert real_model.__class__.__name__ == "ChatOpenAI"


async def test_orchestrator_paid_orders_and_customer_query(orchestrator_env) -> None:
    graph, a2a_client = orchestrator_env
    card = await a2a_client.discover()
    assert card.name == "ShopHub Orders Agent"

    res_paid = await run_orchestrator_turn(
        graph, "Which paid orders have not shipped in 3 days?", TOKEN_A
    )
    assert "1042" in res_paid["answer"]
    assert "1043" in res_paid["answer"]
    assert "1048" not in res_paid["answer"]  # Recent PAID order (< 3 days)
    assert "2041" not in res_paid["answer"]  # Merchant B order must never appear

    tool_calls = [
        tc
        for m in res_paid["messages"]
        if isinstance(m, AIMessage)
        for tc in m.tool_calls
    ]
    assert tool_calls and tool_calls[0]["name"] == "list_orders"
    assert tool_calls[0]["args"] == {"status": "PAID"}

    res_maria = await run_orchestrator_turn(
        graph, "What did customer Maria order last?", TOKEN_A
    )
    assert "1042" in res_maria["answer"]
    assert "149.50" in res_maria["answer"]


async def test_orchestrator_lookup_and_legacy_status_false_failure(orchestrator_env) -> None:
    graph, _ = orchestrator_env

    found = await run_orchestrator_turn(graph, "Look up order 1042", TOKEN_A)
    assert "1042" in found["answer"]
    assert "Maria Gonzalez" in found["answer"]
    assert "PAID" in found["answer"]

    missing = await run_orchestrator_turn(graph, "Look up order 9999", TOKEN_A)
    assert "failed" in missing["answer"].lower() or "not found" in missing["answer"].lower()
    tool_msgs = [m for m in missing["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert '"status": false' in tool_msgs[0].content.lower()

    foreign = await run_orchestrator_turn(graph, "Look up order 2041", TOKEN_A)
    assert "not found" in foreign["answer"].lower()
    assert "Hannah" not in foreign["answer"]


async def test_orchestrator_forwards_bearer_token_per_request(orchestrator_env) -> None:
    graph, _ = orchestrator_env

    res_a = await run_orchestrator_turn(graph, "Look up order 1042", TOKEN_A)
    res_b = await run_orchestrator_turn(graph, "Look up order 2041", TOKEN_B)
    res_b_cross = await run_orchestrator_turn(graph, "Look up order 1042", TOKEN_B)
    res_a_again = await run_orchestrator_turn(graph, "Look up order 1042", TOKEN_A)

    assert "Maria Gonzalez" in res_a["answer"]
    assert "Hannah Abbott" in res_b["answer"]
    assert "not found" in res_b_cross["answer"].lower()
    assert "Maria Gonzalez" in res_a_again["answer"]

    for msg in res_a["messages"] + res_b["messages"]:
        assert "mock-token-merchant" not in str(msg.content)


async def test_fake_model_handles_casual_greetings_without_listing_all_orders(orchestrator_env) -> None:
    graph, _ = orchestrator_env

    greeting = await run_orchestrator_turn(graph, "Hii", TOKEN_A)
    assert "shophub support assistant" in greeting["answer"].lower()
    tool_calls = [tc for m in greeting["messages"] if isinstance(m, AIMessage) for tc in m.tool_calls]
    assert tool_calls == []

    lookup_with_hi = await run_orchestrator_turn(graph, "Hi, look up order 1042", TOKEN_A)
    assert "Maria Gonzalez" in lookup_with_hi["answer"]
