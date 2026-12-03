"""Focused tests for R5 Human-in-the-Loop (HITL) approval workflow."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.responses import JSONResponse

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
                yield chat_http, store_http, chat_app, mutation_calls, store_app


def test_llm_cannot_call_direct_mutation_or_approval_tools() -> None:
    tool_names = {t.name for t in ORDER_TOOLS}
    assert tool_names == {"list_orders", "lookup_order", "request_refund", "request_cancel"}
    assert "refund_order" not in tool_names
    assert "cancel_order" not in tool_names


async def test_refund_proposal_approve_and_duplicate_rejection(hitl_env) -> None:
    chat_http, store_http, chat_app, mutation_calls, _ = hitl_env

    # 1. Request refund -> proposal raised (status=pending), zero Store API mutations.
    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["status"] == "awaiting_approval"
    proposal = body["proposal"]
    assert proposal["status"] == "pending"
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

    # 2. Explicit approve executes refund (proposal status -> executed).
    r2 = await chat_http.post(
        f"/chat/{body['thread_id']}/decision",
        json={"approved": True, "proposal_id": proposal["proposal_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r2.status_code == 200
    decided = r2.json()
    assert decided["status"] == "completed"
    assert decided["decision"] == "approved"
    assert decided["proposal"]["status"] == "executed"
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
    chat_http, store_http, _, mutation_calls, _ = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Cancel order 1041"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["status"] == "awaiting_approval"
    assert body["proposal"]["status"] == "pending"
    assert body["proposal"]["action"] == "cancel"
    assert body["proposal"]["order_id"] == "1041"
    assert body["proposal"]["expected_status"] == "CANCELLED"
    assert mutation_calls == []

    # Reject the proposal (proposal status -> rejected).
    r2 = await chat_http.post(
        f"/chat/{body['thread_id']}/decision",
        json={"approved": False, "proposal_id": body["proposal"]["proposal_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r2.status_code == 200
    rejected = r2.json()
    assert rejected["status"] == "completed"
    assert rejected["decision"] == "rejected"
    assert rejected["proposal"]["status"] == "rejected"
    assert "rejected" in rejected["answer"].lower()
    assert mutation_calls == []

    # A rejected proposal cannot subsequently be approved.
    approve_after_reject = await chat_http.post(
        f"/chat/{body['thread_id']}/decision",
        json={"approved": True, "proposal_id": body["proposal"]["proposal_id"]},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert approve_after_reject.status_code == 409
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
    chat_http, store_http, _, mutation_calls, _ = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    # Missing/invalid/unbound tokens fail closed.
    assert (
        await chat_http.post(
            f"/chat/{thread_id}/decision",
            json={"approved": True, "proposal_id": proposal_id},
        )
    ).status_code == 401
    assert (
        await chat_http.post(
            f"/chat/{thread_id}/decision",
            json={"approved": True, "proposal_id": proposal_id},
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
        json={"approved": True, "proposal_id": proposal_id},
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
    chat_http, store_http, _, mutation_calls, _ = hitl_env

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
    assert stale_res.json()["status"] == "failed"
    assert stale_res.json()["proposal"]["status"] == "failed"
    assert "stale" in stale_res.json()["answer"].lower()
    assert mutation_calls == []


async def test_concurrent_approvals_allow_only_one_mutation_and_return_409(hitl_env) -> None:
    chat_http, _, _, mutation_calls, store_app = hitl_env

    entered = asyncio.Event()
    release = asyncio.Event()

    @store_app.middleware("http")
    async def hold_first_refund(request, call_next):
        if request.url.path == "/orders/refund" and not entered.is_set():
            entered.set()
            await release.wait()
        return await call_next(request)

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    req1 = asyncio.create_task(
        chat_http.post(
            f"/chat/{thread_id}/decision",
            json={"approved": True, "proposal_id": proposal_id},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
    )
    await entered.wait()

    # Second concurrent request arrives while first approval is mid-execution -> immediate 409.
    res2 = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    release.set()
    res1 = await req1

    assert {res1.status_code, res2.status_code} == {200, 409}
    assert res1.status_code == 200
    assert res1.json()["proposal"]["status"] == "executed"
    assert mutation_calls == ["/orders/refund"]


async def test_different_threads_do_not_block_each_other(hitl_env) -> None:
    chat_http, _, _, mutation_calls, store_app = hitl_env

    entered_refund = asyncio.Event()
    release_refund = asyncio.Event()

    @store_app.middleware("http")
    async def hold_refund_only(request, call_next):
        if request.url.path == "/orders/refund":
            entered_refund.set()
            await release_refund.wait()
        return await call_next(request)

    t1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    t2 = await chat_http.post(
        "/chat",
        json={"message": "Cancel order 1041"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    tid1, pid1 = t1.json()["thread_id"], t1.json()["proposal"]["proposal_id"]
    tid2, pid2 = t2.json()["thread_id"], t2.json()["proposal"]["proposal_id"]

    # Hold thread 1's approval inside Store API; thread 2's decision completes independently.
    task1 = asyncio.create_task(
        chat_http.post(
            f"/chat/{tid1}/decision",
            json={"approved": True, "proposal_id": pid1},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
    )
    await entered_refund.wait()

    res2 = await chat_http.post(
        f"/chat/{tid2}/decision",
        json={"approved": True, "proposal_id": pid2},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert res2.status_code == 200
    assert res2.json()["proposal"]["status"] == "executed"

    release_refund.set()
    res1 = await task1
    assert res1.status_code == 200
    assert res1.json()["proposal"]["status"] == "executed"
    assert set(mutation_calls) == {"/orders/refund", "/orders/cancel"}


async def test_backend_mutation_failure_marks_failed_and_prevents_replay(hitl_env) -> None:
    chat_http, store_http, _, mutation_calls, store_app = hitl_env

    fail_refund = True

    @store_app.middleware("http")
    async def inject_backend_failure(request, call_next):
        if request.url.path == "/orders/refund" and fail_refund:
            return JSONResponse(status_code=500, content={"detail": "Payment gateway timeout"})
        return await call_next(request)

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]
    assert r1.json()["proposal"]["status"] == "pending"

    # Approval hits backend 500 -> status=failed, proposal.status=failed, never reports success.
    failed = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert failed.status_code == 200
    failed_body = failed.json()
    assert failed_body["status"] == "failed"
    assert failed_body["proposal"]["status"] == "failed"
    assert "failed" in failed_body["answer"].lower()
    assert "has been refunded" not in failed_body["answer"].lower()
    assert "executed" not in failed_body["answer"].lower()

    # Order 1042 is still PAID.
    lookup = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "PAID"

    # Replaying /decision on the failed proposal is blocked with 409 (no accidental duplicate retry).
    replay = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert replay.status_code == 409
    assert len(mutation_calls) == 0  # Middleware intercepted before route ran

    # Explicit recovery: user initiates a fresh request -> new pending proposal -> succeeds once backend recovers.
    fail_refund = False
    r_retry = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042", "thread_id": thread_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r_retry.status_code == 200
    assert r_retry.json()["status"] == "awaiting_approval"
    new_proposal_id = r_retry.json()["proposal"]["proposal_id"]
    assert new_proposal_id != proposal_id

    ok_res = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": new_proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["status"] == "completed"
    assert ok_res.json()["proposal"]["status"] == "executed"
    assert mutation_calls == ["/orders/refund"]


async def test_decision_requires_non_empty_proposal_id_and_returns_409_on_mismatch(hitl_env) -> None:
    chat_http, store_http, _, mutation_calls, _ = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    # Missing, null, empty, and whitespace-only proposal_id are rejected (422).
    for bad_payload in [
        {"approved": True},
        {"approved": True, "proposal_id": None},
        {"approved": True, "proposal_id": ""},
        {"approved": True, "proposal_id": "   "},
    ]:
        bad_resp = await chat_http.post(
            f"/chat/{thread_id}/decision",
            json=bad_payload,
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert bad_resp.status_code == 422

    # Mismatched non-empty proposal_id returns 409 without resolving the proposal.
    mismatch = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": "different-proposal-id"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert mismatch.status_code == 409
    assert mutation_calls == []

    # Valid proposal_id still succeeds afterwards.
    ok = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert ok.status_code == 200
    assert ok.json()["proposal"]["status"] == "executed"
    lookup = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "REFUNDED"


async def test_approval_exception_releases_claim_and_preserves_pending_checkpoint(hitl_env) -> None:
    chat_http, store_http, chat_app, mutation_calls, _ = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    # Simulate an unhandled exception during graph.ainvoke(Command(resume=...)) before resolution.
    real_ainvoke = chat_app.state.graph.ainvoke
    calls = 0

    async def failing_once_ainvoke(input_arg, config=None, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient graph execution failure")
        return await real_ainvoke(input_arg, config=config, **kwargs)

    chat_app.state.graph.ainvoke = failing_once_ainvoke  # type: ignore[method-assign]
    err_resp = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert err_resp.status_code == 500
    assert mutation_calls == []

    # Claim was released and the pending graph checkpoint is still intact.
    assert proposal_id not in chat_app.state.claimed_proposals
    snap = await chat_app.state.graph.aget_state(
        {"configurable": {"thread_id": thread_id, "auth_header": "", "merchant": "merchant_a"}}
    )
    assert snap.interrupts
    assert snap.interrupts[0].value["proposal_id"] == proposal_id

    # Retrying the same pending proposal now succeeds and keeps the claim permanently.
    retry_resp = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert retry_resp.status_code == 200
    assert retry_resp.json()["proposal"]["status"] == "executed"
    assert proposal_id in chat_app.state.claimed_proposals
    assert mutation_calls == ["/orders/refund"]
    lookup = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "REFUNDED"


async def test_post_resolution_state_read_exception_keeps_claim(hitl_env) -> None:
    chat_http, store_http, chat_app, mutation_calls, _ = hitl_env

    r1 = await chat_http.post(
        "/chat",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    thread_id = r1.json()["thread_id"]
    proposal_id = r1.json()["proposal"]["proposal_id"]

    # Simulate a failure reading state AFTER graph.ainvoke(Command(resume=...)) resolved.
    real_aget_state = chat_app.state.graph.aget_state
    state_calls = 0

    async def fail_second_aget_state(config):
        nonlocal state_calls
        state_calls += 1
        if state_calls == 2:
            raise RuntimeError("post-execution state read failed")
        return await real_aget_state(config)

    chat_app.state.graph.aget_state = fail_second_aget_state  # type: ignore[method-assign]
    err_resp = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert err_resp.status_code == 500
    assert mutation_calls == ["/orders/refund"]
    # Because resolution completed, the claim MUST NOT be released.
    assert proposal_id in chat_app.state.claimed_proposals

    # Subsequent retry must fail with 409 and never execute a duplicate refund.
    chat_app.state.graph.aget_state = real_aget_state  # type: ignore[method-assign]
    dup_resp = await chat_http.post(
        f"/chat/{thread_id}/decision",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert dup_resp.status_code == 409
    assert mutation_calls == ["/orders/refund"]
    lookup = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "REFUNDED"
