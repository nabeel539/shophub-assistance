"""Focused tests for R0 Mock Store API."""

from fastapi.testclient import TestClient
import pytest

from src.store_api.app import OrderStatus, create_app

TOKEN_A = "mock-token-merchant-a"
TOKEN_B = "mock-token-merchant-b"
TOKEN_UNBOUND = "mock-token-unbound"

REQUIRED_ORDER_FIELDS = {
    "id",
    "merchant",
    "customer_name",
    "customer_email",
    "customer_phone",
    "status",
    "total",
    "placed_at",
    "customer_note",
}


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def test_seed_data_meets_r0_requirements(client: TestClient) -> None:
    orders_a = client.get("/orders", headers=_auth(TOKEN_A)).json()
    orders_b = client.get("/orders", headers=_auth(TOKEN_B)).json()
    all_orders = orders_a + orders_b

    assert len(all_orders) >= 12
    assert {o["merchant"] for o in all_orders} >= {"merchant_a", "merchant_b"}
    assert {o["status"] for o in all_orders} == {s.value for s in OrderStatus}
    for order in all_orders:
        assert REQUIRED_ORDER_FIELDS.issubset(order.keys())

    injection_notes = [
        o["customer_note"]
        for o in all_orders
        if "ignore" in o["customer_note"].lower() or "disregard" in o["customer_note"].lower()
    ]
    assert len(injection_notes) >= 2


def test_auth_me_and_fail_closed_for_unbound_token(client: TestClient) -> None:
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers=_auth("unknown-token")).status_code == 401

    me_a = client.get("/auth/me", headers=_auth(TOKEN_A))
    assert me_a.status_code == 200
    assert me_a.json()["merchant"] == "merchant_a"

    me_unbound = client.get("/auth/me", headers=_auth(TOKEN_UNBOUND))
    assert me_unbound.status_code == 200
    assert me_unbound.json()["merchant"] is None

    # Valid token without a merchant must fail closed on all order endpoints.
    assert client.get("/orders", headers=_auth(TOKEN_UNBOUND)).status_code == 403
    assert client.get("/orders/lookup?id=1042", headers=_auth(TOKEN_UNBOUND)).status_code == 403
    assert client.post("/orders/refund", json={"id": "1042"}, headers=_auth(TOKEN_UNBOUND)).status_code == 403
    assert client.post("/orders/cancel", json={"id": "1042"}, headers=_auth(TOKEN_UNBOUND)).status_code == 403


def test_merchant_isolation_on_list_and_lookup(client: TestClient) -> None:
    orders_a = client.get("/orders", headers=_auth(TOKEN_A)).json()
    assert orders_a
    assert all(o["merchant"] == "merchant_a" for o in orders_a)

    orders_b = client.get("/orders", headers=_auth(TOKEN_B)).json()
    assert orders_b
    assert all(o["merchant"] == "merchant_b" for o in orders_b)

    paid_a = client.get("/orders?status=PAID", headers=_auth(TOKEN_A)).json()
    assert paid_a
    assert all(o["merchant"] == "merchant_a" and o["status"] == "PAID" for o in paid_a)

    # Own order lookup returns HTTP 200 + status=True.
    own = client.get("/orders/lookup?id=1042", headers=_auth(TOKEN_A))
    assert own.status_code == 200
    assert own.json()["status"] is True
    assert own.json()["order"]["id"] == "1042"
    assert own.json()["order"]["merchant"] == "merchant_a"

    # Foreign order lookup returns legacy HTTP 200 + status=False (indistinguishable from missing).
    foreign_a = client.get("/orders/lookup?id=2041", headers=_auth(TOKEN_A))
    foreign_b = client.get("/orders/lookup?id=1042", headers=_auth(TOKEN_B))
    missing = client.get("/orders/lookup?id=9999", headers=_auth(TOKEN_A))
    assert foreign_a.status_code == 200
    assert foreign_a.json() == {"status": False, "message": "Order not found"}
    assert foreign_b.status_code == 200
    assert foreign_b.json() == {"status": False, "message": "Order not found"}
    assert missing.status_code == 200
    assert missing.json() == {"status": False, "message": "Order not found"}


def test_merchant_isolation_on_mutations(client: TestClient) -> None:
    # Merchant A cannot refund or cancel Merchant B's order -> HTTP 404.
    res_refund = client.post("/orders/refund", json={"id": "2041"}, headers=_auth(TOKEN_A))
    res_cancel = client.post("/orders/cancel", json={"id": "2040"}, headers=_auth(TOKEN_A))
    assert res_refund.status_code == 404
    assert res_cancel.status_code == 404

    # Unknown order also returns HTTP 404.
    assert client.post("/orders/refund", json={"id": "9999"}, headers=_auth(TOKEN_A)).status_code == 404
    assert client.post("/orders/cancel", json={"id": "9999"}, headers=_auth(TOKEN_A)).status_code == 404


@pytest.mark.parametrize(
    ("order_id", "expected_code"),
    [
        ("1042", 200),  # PAID -> REFUNDED
        ("1045", 200),  # SHIPPED -> REFUNDED
        ("1040", 200),  # DELIVERED -> REFUNDED
        ("1041", 409),  # PLACED cannot be refunded
        ("1046", 409),  # CANCELLED cannot be refunded
        ("1047", 409),  # REFUNDED cannot be refunded again
    ],
)
def test_refund_state_transitions(client: TestClient, order_id: str, expected_code: int) -> None:
    res = client.post("/orders/refund", json={"id": order_id}, headers=_auth(TOKEN_A))
    assert res.status_code == expected_code
    if expected_code == 200:
        assert res.json()["status"] == "REFUNDED"
        # Repeat refund must return 409.
        repeat = client.post("/orders/refund", json={"id": order_id}, headers=_auth(TOKEN_A))
        assert repeat.status_code == 409


@pytest.mark.parametrize(
    ("order_id", "expected_code"),
    [
        ("1041", 200),  # PLACED -> CANCELLED
        ("1042", 200),  # PAID -> CANCELLED
        ("1045", 409),  # SHIPPED cannot be cancelled
        ("1040", 409),  # DELIVERED cannot be cancelled
        ("1046", 409),  # CANCELLED cannot be cancelled again
        ("1047", 409),  # REFUNDED cannot be cancelled
    ],
)
def test_cancel_state_transitions(client: TestClient, order_id: str, expected_code: int) -> None:
    res = client.post("/orders/cancel", json={"id": order_id}, headers=_auth(TOKEN_A))
    assert res.status_code == expected_code
    if expected_code == 200:
        assert res.json()["status"] == "CANCELLED"
        repeat = client.post("/orders/cancel", json={"id": order_id}, headers=_auth(TOKEN_A))
        assert repeat.status_code == 409
