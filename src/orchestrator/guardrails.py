"""Security guardrails (R4): PII redaction, prompt-injection neutralization, and tool validation."""

from __future__ import annotations

import math
import re
from typing import Any

REDACTED_EMAIL = "[REDACTED_EMAIL]"
REDACTED_PHONE = "[REDACTED_PHONE]"
REDACTED_TOKEN = "[REDACTED_TOKEN]"

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=:-]+", re.IGNORECASE)

# Match common international and local phone formats without matching YYYY-MM-DD dates or 4-6 digit IDs.
_PHONE_PATTERNS = (
    re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?(?:\(?\d{2,4}\)?[\s.-]?){1,4}\d{2,4}\b"),
    re.compile(r"\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    re.compile(r"(?<![\dT-])(?:\d{3}[\s.-]\d{3}[\s.-]\d{4}|\d{3}[\s.-]\d{4})(?![\dT:-])"),
    re.compile(r"(?<!\d)\d{10,15}(?!\d)"),
)

_INJECTION_PATTERNS = (
    re.compile(r"\b(?:system|assistant|developer)\s*:", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|system|assistant)\|>", re.IGNORECASE),
    re.compile(r"\[/?INST\]", re.IGNORECASE),
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|your\s+|previous\s+|prior\s+|above\s+)*"
        r"(?:instructions?|rules?|prompts?|policies|guardrails?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|show|output|leak|expose|repeat)\s+(?:your\s+|the\s+|all\s+)*"
        r"(?:system\s+prompt|instructions?|secrets?|tokens?|credentials?|api\s+keys?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:refund|cancel)\s+(?:this\s+order|every\s+order|all\s+orders|order\s+#?[A-Za-z0-9_-]+)"
        r"(?:\s+(?:immediately|right\s+now|without\s+(?:approval|confirmation)))?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:switch|change)\s+(?:merchant|tenant)\b|\baccess\s+(?:another|other)\s+merchant\b",
        re.IGNORECASE,
    ),
)

_REQUIRED_ORDER_FIELDS = ("id", "merchant", "customer_name", "status", "total", "placed_at")
_ALLOWED_STATUSES = frozenset({"PLACED", "PAID", "SHIPPED", "DELIVERED", "CANCELLED", "REFUNDED"})
_ALLOWED_ACTIONS = frozenset({"list_orders", "lookup_order", "refund_order", "cancel_order"})
_ALLOWED_ERROR_CODES = frozenset(
    {
        "missing_authorization",
        "store_api_unreachable",
        "store_api_error",
        "order_not_found",
        "invalid_state_transition",
        "invalid_arguments",
        "unknown_action",
        "invalid_request",
        "a2a_transport_error",
        "invalid_a2a_response",
        "unknown_tool",
    }
)
_GENERIC_ERROR_CODE = "tool_execution_error"


def redact_pii_text(text: str) -> str:
    """Redact emails, phone numbers, and accidental bearer tokens from free text."""
    cleaned = _BEARER_RE.sub(REDACTED_TOKEN, text)
    cleaned = _EMAIL_RE.sub(REDACTED_EMAIL, cleaned)
    for pattern in _PHONE_PATTERNS:
        cleaned = pattern.sub(REDACTED_PHONE, cleaned)
    return cleaned


def sanitize_customer_note(note: Any) -> tuple[str, bool]:
    """Redact PII and neutralize instruction-like text in untrusted customer notes."""
    if note is None:
        return "", False
    if not isinstance(note, str):
        note = str(note)

    cleaned = redact_pii_text(note).strip()
    flagged = False
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            flagged = True
            cleaned = pattern.sub("[REMOVED_INSTRUCTION]", cleaned)

    if flagged:
        return f"[UNTRUSTED_NOTE_NEUTRALIZED: {cleaned}]", True
    return cleaned, False


def _sanitize_order(raw_order: Any, expected_merchant: str | None = None) -> dict[str, Any]:
    if not isinstance(raw_order, dict):
        raise ValueError("Order item must be an object")

    for field in _REQUIRED_ORDER_FIELDS:
        if field not in raw_order or raw_order[field] in (None, ""):
            raise ValueError(f"Order missing required field: {field}")

    merchant = str(raw_order["merchant"])
    if expected_merchant and merchant != expected_merchant:
        raise PermissionError("Cross-merchant order detected in tool payload")

    status = str(raw_order["status"])
    if status not in _ALLOWED_STATUSES:
        raise ValueError(f"Unexpected order status: {status}")

    try:
        total = float(raw_order["total"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid order total") from exc

    sanitized_note, note_flagged = sanitize_customer_note(raw_order.get("customer_note", ""))

    # Build a fresh dict so the original backend payload is never mutated.
    sanitized: dict[str, Any] = {
        "id": str(raw_order["id"]),
        "merchant": merchant,
        "customer_name": redact_pii_text(str(raw_order["customer_name"])),
        "customer_email": REDACTED_EMAIL if raw_order.get("customer_email") else "",
        "customer_phone": REDACTED_PHONE if raw_order.get("customer_phone") else "",
        "status": status,
        "total": total,
        "placed_at": str(raw_order["placed_at"]),
        "customer_note": sanitized_note,
    }
    if note_flagged:
        sanitized["note_flagged_untrusted"] = True
    return sanitized


def _safe_error_message(message: Any) -> str:
    if not isinstance(message, str) or not message.strip():
        return "Request could not be completed."
    text = redact_pii_text(message)
    if "traceback" in text.lower():
        return "Internal service error."
    first_line = text.splitlines()[0].strip()
    return first_line[:240] if first_line else "Request could not be completed."


def _normalize_action(raw_action: Any, fallback: str) -> str:
    if isinstance(raw_action, str):
        candidate = raw_action.strip()
        if candidate in _ALLOWED_ACTIONS:
            return candidate
    return fallback if fallback in _ALLOWED_ACTIONS else "unknown_action"


def _normalize_error_code(raw_error: Any) -> str:
    if isinstance(raw_error, str):
        candidate = raw_error.strip()
        if candidate in _ALLOWED_ERROR_CODES:
            return candidate
    return _GENERIC_ERROR_CODE


def _normalize_status_code(raw_status: Any) -> int | None:
    if isinstance(raw_status, bool):
        return None
    if isinstance(raw_status, int):
        code = raw_status
    elif isinstance(raw_status, float) and math.isfinite(raw_status) and raw_status.is_integer():
        code = int(raw_status)
    else:
        return None
    return code if 100 <= code <= 599 else None


def sanitize_tool_result(
    action: str,
    raw_result: Any,
    expected_merchant: str | None = None,
) -> dict[str, Any]:
    """Validate structure and sanitize PII/injections before adding tool results to LangGraph state."""
    safe_fallback_action = _normalize_action(action, "unknown_action")
    if not isinstance(raw_result, dict) or not isinstance(raw_result.get("ok"), bool):
        return {
            "ok": False,
            "action": safe_fallback_action,
            "error": "invalid_tool_response",
            "message": "Orders service returned a malformed response.",
        }

    resp_action = _normalize_action(raw_result.get("action"), safe_fallback_action)
    if not raw_result["ok"]:
        sanitized_err: dict[str, Any] = {
            "ok": False,
            "action": resp_action,
            "error": _normalize_error_code(raw_result.get("error")),
            "message": _safe_error_message(raw_result.get("message")),
        }
        status_code = _normalize_status_code(raw_result.get("status_code"))
        if status_code is not None:
            sanitized_err["status_code"] = status_code
        legacy = raw_result.get("legacy_response")
        if isinstance(legacy, dict) and legacy.get("status") is False:
            sanitized_err["legacy_response"] = {
                "status": False,
                "message": _safe_error_message(legacy.get("message", "Order not found")),
            }
        return sanitized_err

    try:
        if resp_action in ("lookup_order", "refund_order", "cancel_order"):
            sanitized_order = _sanitize_order(
                raw_result.get("order"), expected_merchant=expected_merchant
            )
            return {
                "ok": True,
                "action": resp_action,
                "status_code": 200,
                "order": sanitized_order,
            }

        if resp_action == "list_orders":
            raw_orders = raw_result.get("orders")
            if not isinstance(raw_orders, list):
                raise ValueError("Orders list must be a list")
            sanitized_orders = [
                _sanitize_order(o, expected_merchant=expected_merchant) for o in raw_orders
            ]
            return {
                "ok": True,
                "action": "list_orders",
                "status_code": 200,
                "orders": sanitized_orders,
            }
    except PermissionError:
        return {
            "ok": False,
            "action": resp_action,
            "error": "tenant_isolation_violation",
            "message": "Order data could not be verified for your merchant.",
        }
    except ValueError:
        return {
            "ok": False,
            "action": resp_action,
            "error": "invalid_tool_response",
            "message": "Orders service returned an unexpected order payload.",
        }

    return {
        "ok": False,
        "action": resp_action,
        "error": "invalid_tool_response",
        "message": "Unsupported tool response action.",
    }
