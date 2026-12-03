"""HTTP client tools for the Orders Sub-agent to call the Mock Store API."""

from __future__ import annotations

from typing import Any

import httpx


def _extract_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text or f"HTTP {response.status_code}"
    if isinstance(payload, dict):
        return str(payload.get("detail") or payload.get("message") or payload)
    return str(payload)


def _missing_auth_error(action: str) -> dict[str, Any]:
    return {
        "ok": False,
        "action": action,
        "status_code": 401,
        "error": "missing_authorization",
        "message": "Missing or invalid Authorization bearer token",
    }


def _parse_json(response: httpx.Response, action: str) -> tuple[Any | None, dict[str, Any] | None]:
    try:
        return response.json(), None
    except ValueError:
        return None, {
            "ok": False,
            "action": action,
            "status_code": 502,
            "error": "store_api_error",
            "message": "Invalid JSON response from Store API",
        }


def _has_bearer_token(auth_header: str | None) -> bool:
    return bool(auth_header and auth_header.lower().startswith("bearer ") and len(auth_header) > 7)


async def list_orders(
    http_client: httpx.AsyncClient,
    store_api_url: str,
    auth_header: str | None,
    status: str | None = None,
) -> dict[str, Any]:
    if not _has_bearer_token(auth_header):
        return _missing_auth_error("list_orders")
    params = {"status": status} if status else None
    try:
        resp = await http_client.get(
            f"{store_api_url.rstrip('/')}/orders",
            params=params,
            headers={"Authorization": auth_header},  # type: ignore[dict-item]
        )
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "action": "list_orders",
            "status_code": 502,
            "error": "store_api_unreachable",
            "message": str(exc),
        }
    if resp.status_code != 200:
        return {
            "ok": False,
            "action": "list_orders",
            "status_code": resp.status_code,
            "error": "store_api_error",
            "message": _extract_detail(resp),
        }
    orders, err = _parse_json(resp, "list_orders")
    if err is not None:
        return err
    return {
        "ok": True,
        "action": "list_orders",
        "status_code": 200,
        "orders": orders,
    }


async def lookup_order(
    http_client: httpx.AsyncClient,
    store_api_url: str,
    auth_header: str | None,
    order_id: str,
) -> dict[str, Any]:
    if not _has_bearer_token(auth_header):
        return _missing_auth_error("lookup_order")
    try:
        resp = await http_client.get(
            f"{store_api_url.rstrip('/')}/orders/lookup",
            params={"id": order_id},
            headers={"Authorization": auth_header},  # type: ignore[dict-item]
        )
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "action": "lookup_order",
            "status_code": 502,
            "error": "store_api_unreachable",
            "message": str(exc),
        }
    if resp.status_code != 200:
        return {
            "ok": False,
            "action": "lookup_order",
            "status_code": resp.status_code,
            "error": "store_api_error",
            "message": _extract_detail(resp),
        }

    # Preserve legacy HTTP 200 + {"status": false, "message": ...} envelope.
    body, err = _parse_json(resp, "lookup_order")
    if err is not None:
        return err
    if not isinstance(body, dict):
        return {
            "ok": False,
            "action": "lookup_order",
            "status_code": 502,
            "error": "store_api_error",
            "message": "Unexpected lookup payload from Store API",
        }
    if body.get("status") is False:
        return {
            "ok": False,
            "action": "lookup_order",
            "status_code": 200,
            "error": "order_not_found",
            "message": body.get("message", "Order not found"),
            "legacy_response": body,
        }
    return {
        "ok": True,
        "action": "lookup_order",
        "status_code": 200,
        "order": body.get("order"),
        "legacy_response": body,
    }


async def _mutate_order(
    http_client: httpx.AsyncClient,
    store_api_url: str,
    auth_header: str | None,
    order_id: str,
    endpoint: str,
    action: str,
) -> dict[str, Any]:
    if not _has_bearer_token(auth_header):
        return _missing_auth_error(action)
    try:
        resp = await http_client.post(
            f"{store_api_url.rstrip('/')}{endpoint}",
            json={"id": order_id},
            headers={"Authorization": auth_header},  # type: ignore[dict-item]
        )
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "action": action,
            "status_code": 502,
            "error": "store_api_unreachable",
            "message": str(exc),
        }

    if resp.status_code == 200:
        order_data, err = _parse_json(resp, action)
        if err is not None:
            return err
        return {
            "ok": True,
            "action": action,
            "status_code": 200,
            "order": order_data,
        }
    if resp.status_code == 404:
        error_code = "order_not_found"
    elif resp.status_code == 409:
        error_code = "invalid_state_transition"
    else:
        error_code = "store_api_error"
    return {
        "ok": False,
        "action": action,
        "status_code": resp.status_code,
        "error": error_code,
        "message": _extract_detail(resp),
    }


async def refund_order(
    http_client: httpx.AsyncClient,
    store_api_url: str,
    auth_header: str | None,
    order_id: str,
) -> dict[str, Any]:
    return await _mutate_order(
        http_client, store_api_url, auth_header, order_id, "/orders/refund", "refund_order"
    )


async def cancel_order(
    http_client: httpx.AsyncClient,
    store_api_url: str,
    auth_header: str | None,
    order_id: str,
) -> dict[str, Any]:
    return await _mutate_order(
        http_client, store_api_url, auth_header, order_id, "/orders/cancel", "cancel_order"
    )


async def execute_order_action(
    http_client: httpx.AsyncClient,
    store_api_url: str,
    auth_header: str | None,
    action: str,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params = args or {}
    if action == "list_orders":
        return await list_orders(
            http_client, store_api_url, auth_header, status=params.get("status")
        )

    order_id = str(params.get("id") or params.get("order_id") or "").strip()
    if action in {"lookup_order", "refund_order", "cancel_order"} and not order_id:
        return {
            "ok": False,
            "action": action,
            "status_code": 400,
            "error": "invalid_arguments",
            "message": "Missing required order 'id'",
        }

    if action == "lookup_order":
        return await lookup_order(http_client, store_api_url, auth_header, order_id)
    if action == "refund_order":
        return await refund_order(http_client, store_api_url, auth_header, order_id)
    if action == "cancel_order":
        return await cancel_order(http_client, store_api_url, auth_header, order_id)

    return {
        "ok": False,
        "action": action,
        "status_code": 400,
        "error": "unknown_action",
        "message": f"Unsupported action: {action}",
    }
