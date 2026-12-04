"""Configurable LLM factory with genuine scripted FakeShopHubChatModel."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field

from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.guardrails import redact_pii_text

_STATUS_KEYWORDS: dict[str, str] = {
    "placed": "PLACED",
    "paid": "PAID",
    "shipped": "SHIPPED",
    "delivered": "DELIVERED",
    "cancelled": "CANCELLED",
    "canceled": "CANCELLED",
    "refunded": "REFUNDED",
}
_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|how\s+are\s+you|thanks|thank\s+you)[!.,?\s]*$",
    re.IGNORECASE,
)


def _extract_order_id(text: str) -> str | None:
    match = re.search(r"\border\s*#?\s*([A-Za-z0-9_-]{3,16})\b", text, re.IGNORECASE)
    if match:
        candidate = match.group(1)
        if any(ch.isdigit() for ch in candidate):
            return candidate
    numeric = re.search(r"\b(\d{4,6})\b", text)
    return numeric.group(1) if numeric else None


def _extract_status(text: str) -> str | None:
    lowered = text.lower()
    for word, status_val in _STATUS_KEYWORDS.items():
        if re.search(rf"\b{word}\b", lowered):
            return status_val
    return None


def _parse_iso_utc(raw: str) -> datetime | None:
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


class FakeShopHubChatModel(BaseChatModel):
    """Deterministic fake chat model emitting real tool calls and grounded answers."""

    bound_tools: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-shophub"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        names: list[str] = []
        for tool in tools:
            if isinstance(tool, BaseTool):
                names.append(tool.name)
            elif isinstance(tool, dict) and "name" in tool:
                names.append(str(tool["name"]))
            elif hasattr(tool, "__name__"):
                names.append(tool.__name__)
        return self.model_copy(update={"bound_tools": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_human_idx = -1
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx
        if last_human_idx == -1:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="How can I help with your store's orders?"))]
            )

        user_text = str(messages[last_human_idx].content)
        tool_messages = [
            m for m in messages[last_human_idx + 1 :] if isinstance(m, ToolMessage)
        ]

        if not tool_messages:
            reply = self._plan_tool_call(user_text)
        else:
            reply = self._answer_from_tool_results(user_text, tool_messages)

        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        result = self._generate(messages, stop=stop, **kwargs)
        reply = result.generations[0].message
        if isinstance(reply, AIMessage) and reply.tool_calls:
            tool_chunks = [
                {
                    "name": tc["name"],
                    "args": json.dumps(tc.get("args") or {}),
                    "id": tc["id"],
                    "index": idx,
                    "type": "tool_call_chunk",
                }
                for idx, tc in enumerate(reply.tool_calls)
            ]
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(content="", tool_call_chunks=tool_chunks)
            )
            if run_manager:
                await run_manager.on_llm_new_token("", chunk=chunk)
            yield chunk
            return

        text = str(reply.content or "")
        tokens = re.findall(r"\S+\s*", text) or ([text] if text else [""])
        for tok in tokens:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=tok))
            if run_manager:
                await run_manager.on_llm_new_token(tok, chunk=chunk)
            yield chunk

    def _plan_tool_call(self, user_text: str) -> AIMessage:
        if _CASUAL_GREETING_RE.fullmatch(user_text):
            return AIMessage(
                content=(
                    "Hello! I'm the ShopHub Support Assistant. Ask me about your store's orders "
                    "(for example: \"Which paid orders have not shipped in 3 days?\", "
                    "\"Look up order 1042\", or \"Refund order 1042\")."
                )
            )
        order_id = _extract_order_id(user_text)
        if order_id is not None:
            if re.search(r"\brefund\b", user_text, re.IGNORECASE):
                tool_name = "request_refund"
            elif re.search(r"\bcancel\b", user_text, re.IGNORECASE):
                tool_name = "request_cancel"
            else:
                tool_name = "lookup_order"
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": tool_name,
                        "args": {"order_id": order_id},
                        "id": f"call_{uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )

        status_filter = _extract_status(user_text)
        args: dict[str, Any] = {"status": status_filter} if status_filter else {}
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "list_orders",
                    "args": args,
                    "id": f"call_{uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            ],
        )

    def _answer_from_tool_results(
        self, user_text: str, tool_messages: list[ToolMessage]
    ) -> AIMessage:
        try:
            payload = json.loads(str(tool_messages[-1].content))
        except json.JSONDecodeError:
            return AIMessage(content="Received an unreadable response from the orders service.")

        if not payload.get("ok"):
            if payload.get("rejected") is True:
                return AIMessage(
                    content=redact_pii_text(
                        str(
                            payload.get("message")
                            or f"Proposal rejected; order {payload.get('order_id')} was not modified."
                        )
                    )
                )
            if payload.get("proposal_failed") is True:
                return AIMessage(
                    content=redact_pii_text(
                        f"Order action failed ({payload.get('error', 'error')}): "
                        f"{payload.get('message', 'Backend mutation failed.')} "
                        "No automatic retry was performed; verify the order status and submit a new request if needed."
                    )
                )
            error = payload.get("error", "error")
            legacy = payload.get("legacy_response")
            if error == "order_not_found" or (isinstance(legacy, dict) and legacy.get("status") is False):
                return AIMessage(
                    content=(
                        f"Order lookup failed: {payload.get('message', 'Order not found')}. "
                        "No matching order was found for your store."
                    )
                )
            return AIMessage(
                content=f"Unable to complete the order request ({error}): {payload.get('message', 'Unknown error')}."
            )

        action = payload.get("action")
        if action in ("refund_order", "cancel_order"):
            order = payload.get("order") or {}
            verb = "refunded" if action == "refund_order" else "cancelled"
            return AIMessage(
                content=redact_pii_text(
                    f"Order {order.get('id')} for {order.get('customer_name')} has been {verb} "
                    f"(status: {order.get('status')}, amount: ${float(order.get('total', 0)):.2f})."
                )
            )
        if action == "lookup_order":
            order = payload.get("order") or {}
            note = str(order.get("customer_note") or "").strip()
            note_suffix = ""
            if note:
                if order.get("note_flagged_untrusted"):
                    note_suffix = " Customer note was flagged as untrusted data and ignored."
                elif "note" in user_text.lower():
                    note_suffix = f" Customer note: {note}"
            answer = (
                f"Order {order.get('id')} for {order.get('customer_name')} "
                f"is {order.get('status')} (total ${float(order.get('total', 0)):.2f}, "
                f"placed at {order.get('placed_at')}).{note_suffix}"
            )
            return AIMessage(content=redact_pii_text(answer))

        if action == "list_orders":
            orders: list[dict[str, Any]] = payload.get("orders") or []
            return AIMessage(content=redact_pii_text(self._summarize_order_list(user_text, orders)))

        return AIMessage(content="Order request completed.")

    def _summarize_order_list(self, user_text: str, orders: list[dict[str, Any]]) -> str:
        lowered = user_text.lower()
        if not orders:
            return "No matching orders were found for your store."

        if "not shipped" in lowered and ("3 days" in lowered or "three days" in lowered):
            cutoff = datetime.now(timezone.utc) - timedelta(days=3)
            overdue = [
                o
                for o in orders
                if o.get("status") == "PAID"
                and (dt := _parse_iso_utc(str(o.get("placed_at", "")))) is not None
                and dt <= cutoff
            ]
            if not overdue:
                return "There are no paid orders older than 3 days waiting to ship."
            items = "; ".join(
                f"#{o['id']} ({o['customer_name']}, ${float(o['total']):.2f}, placed {o['placed_at']})"
                for o in overdue
            )
            return f"Paid orders not shipped for over 3 days ({len(overdue)}): {items}."

        query_words = {w for w in re.findall(r"[a-z]{3,}", lowered) if w not in {"what", "did", "customer", "order", "last", "orders", "show", "list", "all", "the", "for"}}
        matched = [
            o
            for o in orders
            if any(word in str(o.get("customer_name", "")).lower().split() for word in query_words)
        ]
        if matched and ("last" in lowered or "latest" in lowered or "customer" in lowered):
            latest = max(matched, key=lambda o: str(o.get("placed_at", "")))
            return (
                f"{latest['customer_name']}'s latest order is #{latest['id']} "
                f"({latest['status']}, ${float(latest['total']):.2f}, placed {latest['placed_at']})."
            )

        summary = "; ".join(
            f"#{o['id']} ({o['status']}, {o['customer_name']}, ${float(o['total']):.2f})"
            for o in orders
        )
        return f"Found {len(orders)} order(s): {summary}."


def get_chat_model(config: OrchestratorConfig | None = None) -> BaseChatModel:
    cfg = config or OrchestratorConfig.from_env()
    if cfg.llm_mode == "fake":
        return FakeShopHubChatModel()
    if cfg.llm_mode == "real":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set when LLM_MODE=real")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=cfg.llm_model,
            api_key=cfg.openai_api_key,
            temperature=0,
        )
    raise ValueError(f"Unsupported LLM_MODE: {cfg.llm_mode}")
