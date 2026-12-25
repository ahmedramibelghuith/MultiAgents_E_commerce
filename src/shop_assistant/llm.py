"""Claude on Amazon Bedrock, and the tool-use loop that every agent shares."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx2
from anthropic import (
    AsyncAnthropicBedrock,
    BetaFallbackState,
    BetaRefusalFallbackMiddleware,
)

from .config import Settings

logger = logging.getLogger(__name__)

MAX_TOKENS = 16_000
MAX_STEPS = 10


class AgentError(Exception):
    """The agent could not finish its answer."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    # Returns the text for the model and whether the call failed.
    call: Callable[[dict[str, Any]], Awaitable[tuple[str, bool]]]

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


def create_llm(settings: Settings) -> AsyncAnthropicBedrock:
    if settings.llm_provider == "stub":
        from .stub_llm import respond

        # Same SDK and same requests as in production; only the network is replaced.
        return AsyncAnthropicBedrock(
            aws_region=settings.aws_region,
            api_key="stub",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        )

    middleware = []
    if settings.bedrock_fallback_model_id:
        # If a safety classifier declines a request by mistake, retry it on another model.
        # Bedrock has no server-side fallback, and fallback credits aren't documented there.
        middleware.append(
            BetaRefusalFallbackMiddleware([{"model": settings.bedrock_fallback_model_id}], betas=())
        )
    return AsyncAnthropicBedrock(
        aws_region=settings.aws_region, aws_profile=settings.aws_profile, middleware=middleware
    )


async def _run_tool(tools: dict[str, Tool], name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    tool = tools.get(name)
    if tool is None:
        return f"Unknown tool: {name}", True
    try:
        return await tool.call(arguments)
    except Exception:
        logger.exception("Tool %s crashed", name)
        return "The tool is temporarily unavailable.", True


async def run_agent(
    llm: AsyncAnthropicBedrock,
    settings: Settings,
    *,
    system: str,
    tools: Sequence[Tool],
    messages: list[Any],
    fallback_state: BetaFallbackState | None = None,
) -> tuple[str, list[Any]]:
    """Run Claude until it answers. Returns the answer and the extended history.

    `messages` is not modified, so after a failure the caller still has a valid history.
    Earlier messages are never edited: thinking blocks are only valid in the exact
    conversation that produced them.
    """
    history = list(messages)
    by_name = {tool.name: tool for tool in tools}
    definitions = [tool.definition() for tool in tools]

    with fallback_state or BetaFallbackState():
        for _ in range(MAX_STEPS):
            response = await llm.beta.messages.create(
                model=settings.bedrock_model_id,
                max_tokens=MAX_TOKENS,
                # The breakpoint caches the tools and the system prompt, once they are long enough.
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                tools=definitions,
                messages=history,
                output_config={"effort": settings.effort},
            )
            logger.info(
                "model=%s stop=%s input=%s cached=%s output=%s",
                response.model, response.stop_reason, response.usage.input_tokens,
                response.usage.cache_read_input_tokens, response.usage.output_tokens,
            )
            if response.stop_reason == "end_turn":
                text = "\n\n".join(block.text for block in response.content if block.type == "text").strip()
                if not text:
                    raise AgentError("empty answer")
                history.append({"role": "assistant", "content": response.content})
                return text, history
            # Any other stop (refusal, max_tokens...) may hold incomplete calls: run none.
            if response.stop_reason != "tool_use":
                raise AgentError(f"model stopped early: {response.stop_reason}")

            calls = [block for block in response.content if block.type == "tool_use"]
            results = await asyncio.gather(
                *(_run_tool(by_name, call.name, dict(call.input)) for call in calls)
            )
            history.append({"role": "assistant", "content": response.content})
            history.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result", "tool_use_id": call.id,
                            "content": text, "is_error": failed,
                        }
                        for call, (text, failed) in zip(calls, results)
                    ],
                }
            )
    raise AgentError(f"no answer after {MAX_STEPS} steps")


def to_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)
