"""A2A client for discovering and calling the Orders Sub-agent over HTTP JSON-RPC 2.0."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import httpx
from google.protobuf.json_format import MessageToDict, ParseDict

from a2a.client import (
    A2ACardResolver,
    A2AClientError,
    ClientCallContext,
    ClientConfig,
    ClientFactory,
)
from a2a.types import AgentCard, Message, Part, Role, SendMessageRequest


class OrdersA2AClient:
    """Discovers the Orders Agent via its Agent Card and calls skills per request."""

    def __init__(
        self,
        orders_agent_url: str,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._orders_agent_url = orders_agent_url.rstrip("/")
        self._owns_http_client = http_client is None
        self._http_client = http_client or httpx.AsyncClient(timeout=15.0)
        self._agent_card: AgentCard | None = None

    async def discover(self) -> AgentCard:
        resolver = A2ACardResolver(self._http_client, self._orders_agent_url)
        self._agent_card = await resolver.get_agent_card()
        return self._agent_card

    async def call_action(
        self,
        action: str,
        args: dict[str, Any] | None,
        auth_header: str,
    ) -> dict[str, Any]:
        try:
            card = self._agent_card or await self.discover()
            client = ClientFactory(
                ClientConfig(httpx_client=self._http_client, streaming=False)
            ).create(card)
            request = SendMessageRequest(
                message=Message(
                    message_id=str(uuid4()),
                    role=Role.ROLE_USER,
                    parts=[ParseDict({"data": {"action": action, "args": args or {}}}, Part())],
                )
            )
            call_ctx = (
                ClientCallContext(service_parameters={"Authorization": auth_header})
                if auth_header
                else None
            )
            events = [event async for event in client.send_message(request, context=call_ctx)]
        except (httpx.HTTPError, A2AClientError, ValueError) as exc:
            return {
                "ok": False,
                "action": action,
                "error": "a2a_transport_error",
                "message": str(exc),
            }

        if not events or not events[0].HasField("message") or not events[0].message.parts:
            return {
                "ok": False,
                "action": action,
                "error": "invalid_a2a_response",
                "message": "Orders agent returned no message parts",
            }
        part_dict = MessageToDict(events[0].message.parts[0])
        data = part_dict.get("data")
        if not isinstance(data, dict):
            return {
                "ok": False,
                "action": action,
                "error": "invalid_a2a_response",
                "message": "Orders agent response missing structured data payload",
            }
        return data

    async def aclose(self) -> None:
        if self._owns_http_client:
            await self._http_client.aclose()
