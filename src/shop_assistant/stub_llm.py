"""Offline replacement for Bedrock: fixed rules, no intelligence.

It receives the real HTTP requests of the Anthropic SDK and answers in the same format,
so everything around the model runs for real. Answers start with "[stub]".
"""

import json
import re
import uuid
from typing import Any

import httpx2

ORDER_ID = re.compile(r"ORD-\d+", re.IGNORECASE)
REFUND = re.compile(r"rembours|refund|retour", re.IGNORECASE)
ORDER = re.compile(r"commande|order|colis|livr|ORD-", re.IGNORECASE)


def reply(content: list[dict[str, Any]]) -> httpx2.Response:
    """Build a Bedrock response holding these content blocks."""
    calls = any(block["type"] == "tool_use" for block in content)
    return httpx2.Response(
        200,
        json={
            "id": f"msg_{uuid.uuid4().hex}",
            "type": "message",
            "role": "assistant",
            "model": "stub",
            "content": content,
            "stop_reason": "tool_use" if calls else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    )


def text(value: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": value}]


def call(name: str, **arguments: Any) -> list[dict[str, Any]]:
    return [{"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex}", "name": name, "input": arguments}]


def _plain(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content)


def respond(request: httpx2.Request) -> httpx2.Response:
    body = json.loads(request.content)
    tools = {tool["name"] for tool in body.get("tools", [])}
    last = body["messages"][-1]["content"]

    if isinstance(last, list) and last[0]["type"] == "tool_result":
        return reply(_after_tool(tools, body["messages"], last[0]))

    message = _plain(last)
    order = ORDER_ID.search(message)
    order_id = order.group().upper() if order else None

    if "ask_refunds_agent" in tools:  # orchestrator
        if REFUND.search(message):
            return reply(call("ask_refunds_agent", request=message))
        if ORDER.search(message):
            return reply(call("ask_orders_agent", request=message))
        return reply(text("[stub] Bonjour ! Je peux suivre une commande ou préparer un remboursement."))
    if "prepare_refund" in tools:  # refunds agent
        return reply(call("check_refund_eligibility", order_id=order_id) if order_id else call("list_refunds"))
    return reply(call("get_order", order_id=order_id) if order_id else call("list_orders"))


def _after_tool(tools: set[str], messages: list[dict[str, Any]], result: dict[str, Any]) -> list[dict[str, Any]]:
    output = _plain(result["content"])
    if result.get("is_error") or "ask_refunds_agent" in tools:
        return text(output if output.startswith("[stub]") else f"[stub] {output}")
    used = next(block["name"] for block in messages[-2]["content"] if block["type"] == "tool_use")
    data = json.loads(output)
    if used == "check_refund_eligibility":
        refundable = [item["id"] for item in data["items"] if item["refundable"]]
        if refundable:
            return call("prepare_refund", order_id=data["order_id"], item_ids=refundable, reason="Demande du client")
        reasons = "; ".join(f"{item['name']}: {item['reason_not_refundable']}" for item in data["items"])
        return text(f"[stub] Aucun article remboursable. {reasons}")
    if used == "prepare_refund":
        return text(
            f"[stub] Remboursement {data['id']} de {data['amount_cents'] / 100:.2f} EUR préparé"
            f" ({', '.join(data['items'])}). Il attend votre confirmation sur le site."
        )
    if used == "get_order":
        items = ", ".join(item["name"] for item in data["items"])
        return text(f"[stub] Commande {data['id']} : {data['status']}. Articles : {items}.")
    rows = data.get("orders") or data.get("refunds") or []
    return text("[stub] " + ("; ".join(f"{row['id']} : {row['status']}" for row in rows) or "Aucun résultat."))
