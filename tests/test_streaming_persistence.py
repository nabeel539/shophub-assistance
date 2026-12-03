"""Focused tests for R6 SSE streaming and R7 checkpointer persistence across restarts."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from src.orchestrator.app import create_app as create_chat_app
from src.orchestrator.config import OrchestratorConfig
from src.orders_agent.server import create_app as create_orders_app
from src.store_api.app import create_app as create_store_app

TOKEN_A = "mock-token-merchant-a"
TOKEN_B = "mock-token-merchant-b"
TOKEN_UNBOUND = "mock-token-unbound"


def _parse_sse(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_name = "message"
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_line = line[len("data:") :].strip()
        if data_line:
            events.append((event_name, json.loads(data_line)))
    return events


@pytest.fixture()
async def stream_env():
    store_app = create_store_app()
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
                yield chat_http, store_http


async def test_sse_stream_emits_tool_and_token_events(stream_env) -> None:
    chat_http, _ = stream_env

    # Fail closed before streaming starts.
    unauth = await chat_http.post("/chat/stream", json={"message": "List paid orders"})
    assert unauth.status_code == 401
    unbound = await chat_http.post(
        "/chat/stream",
        json={"message": "List paid orders"},
        headers={"Authorization": f"Bearer {TOKEN_UNBOUND}"},
    )
    assert unbound.status_code == 403

    resp = await chat_http.post(
        "/chat/stream",
        json={"message": "Which paid orders have not shipped in 3 days?"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    names = [name for name, _ in events]
    assert "tool_started" in names
    assert "tool_finished" in names
    assert "token" in names
    assert names[-1] == "done"

    tool_started = next(data for name, data in events if name == "tool_started")
    tool_finished = next(data for name, data in events if name == "tool_finished")
    assert tool_started["tool"] == "list_orders"
    assert tool_finished == {"tool": "list_orders", "ok": True}

    token_text = "".join(data["text"] for name, data in events if name == "token")
    done_payload = events[-1][1]
    assert done_payload["status"] == "completed"
    assert done_payload["merchant"] == "merchant_a"
    assert "1042" in token_text
    assert "1043" in token_text
    assert done_payload["answer"] == token_text


async def test_sse_stream_hitl_proposal_and_decision_stream(stream_env) -> None:
    chat_http, store_http = stream_env

    r1 = await chat_http.post(
        "/chat/stream",
        json={"message": "Refund order 1042"},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r1.status_code == 200
    events1 = _parse_sse(r1.text)
    names1 = [name for name, _ in events1]
    assert "tool_started" in names1
    assert "tool_finished" in names1
    assert "proposal" in names1
    assert names1[-1] == "done"
    done1 = events1[-1][1]
    assert done1["status"] == "awaiting_approval"
    thread_id = done1["thread_id"]
    proposal_id = done1["proposal"]["proposal_id"]

    # Stream the approval execution.
    r2 = await chat_http.post(
        f"/chat/{thread_id}/decision/stream",
        json={"approved": True, "proposal_id": proposal_id},
        headers={"Authorization": f"Bearer {TOKEN_A}"},
    )
    assert r2.status_code == 200
    events2 = _parse_sse(r2.text)
    names2 = [name for name, _ in events2]
    assert "tool_started" in names2
    assert "tool_finished" in names2
    assert "token" in names2
    assert names2[-1] == "done"
    done2 = events2[-1][1]
    assert done2["status"] == "completed"
    assert done2["decision"] == "approved"
    assert done2["proposal"]["status"] == "executed"
    assert "1042" in done2["answer"]

    lookup = await store_http.get(
        "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
    )
    assert lookup.json()["order"]["status"] == "REFUNDED"


def test_sqlite_persistence_survives_process_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "checkpoints.db"
    cfg = OrchestratorConfig(
        llm_mode="fake",
        llm_model="gpt-4o-mini",
        openai_api_key="",
        store_api_url="http://store-api",
        orders_agent_url="http://orders-agent",
        checkpoint_uri=f"sqlite:///{db_file}",
    )

    store_app = create_store_app()
    store_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=store_app), base_url="http://store-api"
    )
    orders_app = create_orders_app(
        store_api_url="http://store-api",
        agent_url="http://orders-agent",
        http_client=store_http,
    )
    a2a_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=orders_app), base_url="http://orders-agent"
    )

    # Process 1: start a conversation and create an interrupted refund proposal.
    app1 = create_chat_app(settings=cfg, store_http=store_http, a2a_http=a2a_http)
    with TestClient(app1) as client1:
        q_resp = client1.post(
            "/chat",
            json={"message": "Which paid orders have not shipped in 3 days?"},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert q_resp.status_code == 200
        chat_tid = q_resp.json()["thread_id"]

        prop_resp = client1.post(
            "/chat",
            json={"message": "Refund order 1042"},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert prop_resp.status_code == 200
        assert prop_resp.json()["status"] == "awaiting_approval"
        hitl_tid = prop_resp.json()["thread_id"]
        proposal_id = prop_resp.json()["proposal"]["proposal_id"]

    assert db_file.exists()

    # Process 2 (fresh FastAPI app & empty in-memory app.state): restore from SQLite.
    app2 = create_chat_app(settings=cfg, store_http=store_http, a2a_http=a2a_http)
    with TestClient(app2) as client2:
        # 1. Cross-merchant access to restored thread must still fail with 403.
        hijack = client2.post(
            "/chat",
            json={"message": "Continue", "thread_id": chat_tid},
            headers={"Authorization": f"Bearer {TOKEN_B}"},
        )
        assert hijack.status_code == 403

        # 2. Merchant A can continue the restored thread.
        cont = client2.post(
            "/chat",
            json={"message": "Look up order 1042", "thread_id": chat_tid},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert cont.status_code == 200
        assert "1042" in cont.json()["answer"]

        # 3. Merchant B cannot approve Merchant A's restored proposal.
        cross_decide = client2.post(
            f"/chat/{hitl_tid}/decision",
            json={"approved": True, "proposal_id": proposal_id},
            headers={"Authorization": f"Bearer {TOKEN_B}"},
        )
        assert cross_decide.status_code == 403

        # 4. Merchant A approves the restored interrupted proposal after restart.
        approve = client2.post(
            f"/chat/{hitl_tid}/decision",
            json={"approved": True, "proposal_id": proposal_id},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert approve.status_code == 200
        assert approve.json()["status"] == "completed"
        assert approve.json()["proposal"]["status"] == "executed"

        # 5. Re-approval after restart & execution is blocked with 409.
        replay = client2.post(
            f"/chat/{hitl_tid}/decision",
            json={"approved": True, "proposal_id": proposal_id},
            headers={"Authorization": f"Bearer {TOKEN_A}"},
        )
        assert replay.status_code == 409

    # Verify Store API actually executed the refund once.
    with TestClient(store_app) as store_client:
        order_1042 = store_client.get(
            "/orders/lookup?id=1042", headers={"Authorization": f"Bearer {TOKEN_A}"}
        ).json()["order"]
        assert order_1042["status"] == "REFUNDED"

    # Verify neither bearer tokens nor raw customer PII were written into SQLite checkpoints.
    conn = sqlite3.connect(db_file)
    try:
        blobs = conn.execute("SELECT checkpoint, metadata FROM checkpoints").fetchall()
        writes = conn.execute("SELECT value FROM writes").fetchall()
        raw_bytes = b"".join(
            part for row in (*blobs, *writes) for part in row if isinstance(part, (bytes, bytearray))
        )
        assert b"mock-token-merchant" not in raw_bytes
        assert b"@example.com" not in raw_bytes
        assert b"+1-555-" not in raw_bytes
    finally:
        conn.close()
