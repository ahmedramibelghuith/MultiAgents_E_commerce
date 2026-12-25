"""A specialist agent: Claude with a few MCP tools, served over A2A."""

import logging
from dataclasses import dataclass

from a2a.auth.user import User
from a2a.helpers import new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    DefaultServerCallContextBuilder,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from anthropic import AsyncAnthropicBedrock
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ..auth import AGENT_SCOPES, SHOP_MCP, BearerAuthMiddleware, Principal, delegate
from ..config import Settings
from ..llm import run_agent
from ..mcp_client import shop_client, shop_tools

logger = logging.getLogger(__name__)

MAX_REQUEST_CHARS = 8_000


@dataclass(frozen=True)
class Specialist:
    name: str
    url: str
    description: str  # read by the orchestrator's model to choose an agent
    skill: AgentSkill
    system_prompt: str
    mcp_tools: frozenset[str]

    def card(self) -> AgentCard:
        return AgentCard(
            name=self.name,
            description=self.description,
            version="1.0.0",
            supported_interfaces=[
                AgentInterface(url=f"{self.url}/", protocol_binding="JSONRPC", protocol_version="1.0")
            ],
            capabilities=AgentCapabilities(streaming=False, push_notifications=False),
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain"],
            skills=[self.skill],
            security_schemes={
                "bearer": SecurityScheme(
                    http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer", bearer_format="JWT")
                )
            },
            security_requirements=[SecurityRequirement(schemes={"bearer": StringList()})],
        )


class PrincipalUser(User):
    def __init__(self, principal: Principal):
        self._principal = principal

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def user_name(self) -> str:
        return self._principal.subject  # also keeps each user's A2A tasks private


class PrincipalContextBuilder(DefaultServerCallContextBuilder):
    def build(self, request: Request) -> ServerCallContext:
        context = super().build(request)  # keeps the headers: the SDK reads A2A-Version there
        context.state["headers"].pop("authorization", None)
        context.state["principal"] = request.scope["principal"]
        return context

    def build_user(self, request: Request) -> User:
        return PrincipalUser(request.scope["principal"])  # set by BearerAuthMiddleware


class SpecialistExecutor(AgentExecutor):
    """Handles each request on its own: nothing is remembered from one to the next."""

    def __init__(self, spec: Specialist, settings: Settings, llm: AsyncAnthropicBedrock):
        self.spec = spec
        self.settings = settings
        self.llm = llm

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)

        request = context.get_user_input().strip()
        if not request or len(request) > MAX_REQUEST_CHARS:
            await updater.reject(new_text_message("The request is empty or too long."))
            return
        await updater.start_work()
        try:
            answer = await self._answer(context.call_context.state["principal"], request)
        except Exception:
            # Details stay in this agent's log: other services don't need them.
            logger.exception("%s failed on task %s", self.spec.name, task.id)
            await updater.failed(new_text_message("The agent could not process the request."))
            return
        await updater.add_artifact([new_text_part(answer)], name="answer")
        await updater.complete()

    async def _answer(self, principal: Principal, request: str) -> str:
        token = delegate(
            self.settings, principal,
            actor=self.spec.name, audience=SHOP_MCP, allowed=AGENT_SCOPES[self.spec.name],
        )
        async with shop_client(self.settings, token) as client:
            answer, _ = await run_agent(
                self.llm,
                self.settings,
                system=self.spec.system_prompt,
                tools=await shop_tools(client, self.spec.mcp_tools),
                messages=[{"role": "user", "content": request}],
            )
        return answer

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def create_app(spec: Specialist, settings: Settings, llm: AsyncAnthropicBedrock) -> Starlette:
    card = spec.card()
    handler = DefaultRequestHandler(
        agent_executor=SpecialistExecutor(spec, settings, llm),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )

    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return Starlette(
        routes=[
            Route("/health", health),
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, "/", context_builder=PrincipalContextBuilder()),
        ],
        middleware=[
            Middleware(
                BearerAuthMiddleware,
                settings=settings,
                audience=spec.name,
                public_paths=frozenset({"/health", AGENT_CARD_WELL_KNOWN_PATH}),
            )
        ],
    )
