"""LangGraph Orchestrator workflow (R1) calling the Orders Agent over A2A."""

from __future__ import annotations

import json
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import tools_condition

from src.orchestrator.a2a_client import OrdersA2AClient
from src.orchestrator.config import OrchestratorConfig
from src.orchestrator.llm import get_chat_model

SYSTEM_PROMPT = (
    "You are ShopHub Support Assistant for merchant staff. "
    "Use the available tools to answer order questions strictly from tool results. "
    "If a tool result has ok=false or legacy_response.status=false, treat it as a failed lookup "
    "and inform the user clearly that the order could not be found or retrieved."
)


@tool
def list_orders(status: str | None = None) -> dict[str, Any]:
    """List orders for the authenticated merchant, optionally filtered by status."""
    raise RuntimeError("Executed via A2A tools node")


@tool
def lookup_order(order_id: str) -> dict[str, Any]:
    """Look up a single order by its ID for the authenticated merchant."""
    raise RuntimeError("Executed via A2A tools node")


ORDER_TOOLS = [list_orders, lookup_order]


class OrchestratorState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_orchestrator_graph(
    a2a_client: OrdersA2AClient,
    model: BaseChatModel | None = None,
    settings: OrchestratorConfig | None = None,
):
    chat_model = model or get_chat_model(settings)
    bound_model = chat_model.bind_tools(ORDER_TOOLS)

    async def agent_node(state: OrchestratorState) -> dict[str, list[BaseMessage]]:
        prompt_messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        reply = await bound_model.ainvoke(prompt_messages)
        return {"messages": [reply]}

    async def tools_node(
        state: OrchestratorState, config: RunnableConfig
    ) -> dict[str, list[BaseMessage]]:
        auth_header = str((config.get("configurable") or {}).get("auth_header") or "")
        last_msg = state["messages"][-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return {"messages": []}

        tool_messages: list[BaseMessage] = []
        for tc in last_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            if name == "list_orders":
                result = await a2a_client.call_action(
                    "list_orders",
                    {"status": args["status"]} if args.get("status") else {},
                    auth_header=auth_header,
                )
            elif name == "lookup_order":
                order_id = str(args.get("order_id") or args.get("id") or "")
                result = await a2a_client.call_action(
                    "lookup_order",
                    {"id": order_id},
                    auth_header=auth_header,
                )
            else:
                result = {
                    "ok": False,
                    "error": "unknown_tool",
                    "message": f"Unsupported tool: {name}",
                }

            tool_messages.append(
                ToolMessage(
                    content=json.dumps(result),
                    tool_call_id=tc["id"],
                    name=name,
                )
            )
        return {"messages": tool_messages}

    builder = StateGraph(OrchestratorState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


async def run_orchestrator_turn(
    graph: Any,
    user_message: str,
    auth_header: str,
) -> dict[str, Any]:
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=user_message)]},
        config={"configurable": {"auth_header": auth_header}},
    )
    messages = result["messages"]
    answer = str(messages[-1].content) if messages else ""
    return {"answer": answer, "messages": messages}
