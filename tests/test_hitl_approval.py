"""Focused tests for R5 Human-in-the-Loop (HITL) approval workflow."""

from __future__ import annotations

import httpx
import pytest

from src.orchestrator.app import create_app as create_chat_app
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.graph import ORDER_TOOLS
from src.orders_agent.server import create_app as create_orders_app
from src.store_api.app import create_app as create_store_app

TOKEN_A = "mock-token-merchant-a"
TOKEN_B = "mock-token-merchant-b"
TOKEN_UNBOUND = "mock-token-unbound"


@pytest.fixture()
async def hitl_env():
    store_app = create_store_app()
    mutation_calls: list[str] = []

    @store_app.middleware("http")
    async def track_mutations(request, call_next):
        if request.url.path in {"/orders/refund", "/orders/cancel"}:
            mutation_calls.append(request.url.path)
        return await call_next(request)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=store_app), base_url="http://store-api"
    ) as store_http:
        orders_app = create_orders_app(
            store_api_url="http://store-api",
            agent_url="http://orders-agent",
            http_client=store_http,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=orders_app), base_url="http://orders-agent"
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
                transport=httpx.ASGITransport(app=chat_app), base_url="http://chat-api"
            ) as chat_http:
                yield chat_http, store_http, chat_app, mutation_calls


def test_llm_cannot_call_direct_mutation_or_approval_tools() -> None:
    tool_names = {t.name for t in ORDER_TOOLS}
    assert tool_names == {"list_orders", "lookup_order", "request_refund", "request_cancel"}
    assert "refund_order" not in tool_names
    assert "cancel_order" not in tool_names


async def test_refund_proposal_approve_and_duplicate_rejection(hitl_env) -> None:
    chat_http, store_http, chat_app, mutation_calls = hitl_env

    # 1. Request refund -> proposal raised, zero Store API mutations.
    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["status"] == "awaiting_approval"
    proposal = body["proposal"]
    assert proposal["order_id"] == "1042"
    assert proposal["merchant"] == "merchant_a"
    assert proposal["action"] == "refund"
    assert proposal["current_status"] == "PAID"
    assert proposal["expected_status"] == "REFUNDED"
    assert proposal["amount"] == 149.50
    assert proposal["expected_change"]
    assert mutation_calls == []

    # Verify Store API still shows PAID.
    lookup_before = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup_before.json()["order"]["status"] == "PAID"

    # Sending another chat message while approval is pending returns 409.
    pending_block = await chat_http.post(
        "/chat",
        json={"message": "List paid orders", "thread_id": body["thread_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert pending_block.status_code == 409

    # 2. Explicit approve executes refund.
    r2 = await chat_http.post(
        f"/chat/{body['thread_id']}/decision",
        json={"approved": True, "proposal_id": proposal["proposal_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r2.status_code == 200
    decided = r2.json()
    assert decided["status"] == "completed"
    assert decided["decision"] == "approved"
    assert "1042" in decided["answer"]
    assert "refunded" in decided["answer"].lower()
    assert mutation_calls == ["/orders/refund"]

    lookup_after = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup_after.json()["order"]["status"] == "REFUNDED"

    # PII never stored in thread messages.
    serialized = "\n".join(str(m.content) for m in chat_app.state.threads[body["thread_id"]]["messages"])
    assert "@example.com" not in serialized
    assert "+1-555-" not in serialized

    # 3. Duplicate approval attempt fails with 409 and does not mutate again.
    dup = await chat_http.post(
        f"/chat/{body['thread_id']}/decision",
        json={"approved": True, "proposal_id": proposal["proposal_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert dup.status_code == 409
    assert mutation_calls == ["/orders/refund"]


async def test_cancel_proposal_reject_never_executes(hitl_env) -> None:
    chat_http, store_http, _, mutation_calls = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Cancel order 1041"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["status"] == "awaiting_approval"
    assert body["proposal"]["action"] == "cancel"
    assert body["proposal"]["order_id"] == "1041"
    assert body["proposal"]["expected_status"] == "CANCELLED"
    assert mutation_calls == []

    # Reject the proposal.
    r2 = await chat_http.post(
        f"/chat/{body['thread_id']}/decision",
        json={"approved": False, "proposal_id": body["proposal"]["proposal_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r2.status_code == 200
    rejected = r2.json()
    assert rejected["status"] == "completed"
    assert rejected["decision"] == "rejected"
    assert "rejected" in rejected["answer"].lower()
    assert mutation_calls == []

    # Order 1041 remains PLACED.
    lookup = await store_http.get(
        "/orders/lookup?id=1041", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "PLACED"

    # Thread can continue normally after rejection.
    follow_up = await chat_http.post(
        "/chat",
        json={"message": "Look up order 1041", "thread_id": body["thread_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert follow_up.status_code == 200
    assert "PLACED" in follow_up.json()["answer"]


async def test_decision_security_cross_merchant_unbound_and_mismatched_id(hitl_env) -> None:
    chat_http, store_http, _, mutation_calls = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    # Missing/invalid/unbound tokens fail closed.
    assert (
        await chat_http.post(f"/chat/{thread_id}/decision", json={"approved": True})
    ).status_code == 401
    assert (
        await chat_http.post(
            f"/chat/{thread_id}/decision",
            json={"approved": True},
            headers={"Authorization": f"Bearer {TOKEN_UNBOUND}"},
        )
    ).status_code == 403

    # Merchant B cannot approve Merchant A's proposal.
    cross = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_B}"},
    )
    assert cross.status_code == 403

    # Unknown thread returns 404.
    unknown = await chat_http.post(
        "/chat/nonexistent-thread/decision",
        json={"approved": True},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert unknown.status_code == 404

    # Mismatched proposal_id returns 409 without executing.
    wrong_id = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": "wrong-proposal-id"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert wrong_id.status_code == 409
    assert mutation_calls == []

    # Order 1042 is still PAID.
    lookup = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "PAID"


async def test_stale_proposal_and_ineligible_requests_do_not_execute(hitl_env) -> None:
    chat_http, store_http, _, mutation_calls = hitl_env

    # Ineligible status (PLACED order 1041 cannot be refunded) -> no proposal raised.
    ineligible = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1041"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert ineligible.status_code == 200
    assert ineligible.json()["status"] == "completed"
    assert ineligible.json()["proposal"] is None
    assert "cannot refund" in ineligible.json()["answer"].lower()

    # Foreign order refund request -> fails lookup, no proposal raised.
    foreign = await chat_http.post(
        "/chat",
        json={"message": "Refund order 2041"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert foreign.status_code == 200
    assert foreign.json()["status"] == "completed"
    assert foreign.json()["proposal"] is None

    # Create a refund proposal for 1042, then mutate 1042 externally before approval.
    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    ext_cancel = await store_http.post(
        "/orders/cancel", json={"id": "1042"}, headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert ext_cancel.status_code == 200
    mutation_calls.clear()

    # Approval re-check detects state drift (PAID -> CANCELLED) and blocks /orders/refund.
    stale_res = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert stale_res.status_code == 200
    assert "stale" in stale_res.json()["answer"].lower()
    assert mutation_calls == []
