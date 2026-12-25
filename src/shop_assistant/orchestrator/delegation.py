"""The orchestrator's tools: one per specialist agent, discovered and called over A2A."""

import asyncio
import logging
from urllib.parse import urlsplit

import httpx2
from a2a.client import A2ACardResolver, ClientCallContext, ClientConfig, ClientFactory
from a2a.helpers import get_artifact_text, new_text_message
from a2a.types.a2a_pb2 import AgentCard, Role, SendMessageRequest, TaskState

from ..auth import AGENT_SCOPES, ORCHESTRATOR, Principal, delegate
from ..config import Settings
from ..llm import Tool

logger = logging.getLogger(__name__)

AGENT_TIMEOUT = 180.0


def _origin(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    return parts.scheme, parts.netloc


class AgentDirectory:
    def __init__(self, settings: Settings, agent_urls: dict[str, str]):
        self.settings = settings
        self.agent_urls = agent_urls
        self.http = httpx2.AsyncClient(timeout=30)
        self._cards: dict[str, AgentCard] = {}
        self._lock = asyncio.Lock()

    async def close(self) -> None:
        await self.http.aclose()

    async def cards(self) -> dict[str, AgentCard]:
        """Agent cards, fetched once so that the tools stay the same during a conversation."""
        async with self._lock:
            if not self._cards:
                self._cards = {
                    name: await self._fetch(name, url) for name, url in sorted(self.agent_urls.items())
                }
        return self._cards

    async def _fetch(self, name: str, url: str) -> AgentCard:
        card = await A2ACardResolver(self.http, url).get_agent_card()
        # User tokens are sent to the address in the card, so it must be the configured one.
        if card.name != name or any(_origin(i.url) != _origin(url) for i in card.supported_interfaces):
            raise RuntimeError(f"Unexpected agent card at {url}")
        return card

    async def tools(self, principal: Principal, context_id: str) -> list[Tool]:
        return [self._tool(name, card, principal, context_id) for name, card in (await self.cards()).items()]

    def _tool(self, name: str, card: AgentCard, principal: Principal, context_id: str) -> Tool:
        async def call(arguments: dict) -> tuple[str, bool]:
            request = arguments.get("request")
            if not isinstance(request, str) or not request.strip():
                return "`request` must be a non-empty text.", True
            return await self._ask(name, card, principal, context_id, request)

        return Tool(
            name=f"ask_{name.replace('-', '_')}",
            description=card.description,
            input_schema={
                "type": "object",
                "properties": {
                    "request": {
                        "type": "string",
                        "description": (
                            "What you need, in full sentences. The agent does not see the "
                            "conversation, so include order numbers, items and reasons."
                        ),
                    }
                },
                "required": ["request"],
                "additionalProperties": False,
            },
            call=call,
        )

    async def _ask(
        self, name: str, card: AgentCard, principal: Principal, context_id: str, request: str
    ) -> tuple[str, bool]:
        token = delegate(
            self.settings, principal, actor=ORCHESTRATOR, audience=name, allowed=AGENT_SCOPES[name]
        )
        client = ClientFactory(ClientConfig(httpx_client=self.http, streaming=False)).create(card)
        message = new_text_message(request, context_id=context_id, role=Role.ROLE_USER)
        call_context = ClientCallContext(
            service_parameters={"Authorization": f"Bearer {token}"}, timeout=AGENT_TIMEOUT
        )
        task = None
        async for event in client.send_message(SendMessageRequest(message=message), context=call_context):
            if event.HasField("task"):
                task = event.task
        if task is None or task.status.state != TaskState.TASK_STATE_COMPLETED:
            logger.warning("%s did not complete the task", name)
            return f"{name} could not process the request.", True
        return "\n".join(get_artifact_text(artifact) for artifact in task.artifacts), False
