"""Offline replacement for Bedrock: fixed rules, no intelligence.

It receives the real HTTP requests of the Anthropic SDK and answers in the same format,
so everything around the model runs for real. Answers start with "[stub]" and are in French
if the request looks French, else in English.
"""

import json
import re
import uuid
from typing import Any

import httpx2

ORDER_ID = re.compile(r"ORD-\d+", re.IGNORECASE)
REFUND = re.compile(r"rembours|refund|retour", re.IGNORECASE)
ORDER = re.compile(r"commande|order|colis|livr|deliver|parcel|ORD-", re.IGNORECASE)
FRENCH = re.compile(
    r"\b(où|je|j|ma|mon|mes|le|la|les|un|une|est|bonjour|merci|oui)\b|commande|colis|livraison|rembours", re.IGNORECASE
)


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
    french = bool(FRENCH.search(message))
    order = ORDER_ID.search(message)
    order_id = order.group().upper() if order else None

    if "ask_refunds_agent" in tools:  # orchestrator
        if REFUND.search(message):
            return reply(call("ask_refunds_agent", request=message))
        if ORDER.search(message):
            return reply(call("ask_orders_agent", request=message))
        if french:
            return reply(text("[stub] Bonjour ! Je peux suivre une commande ou préparer un remboursement."))
        return reply(text("[stub] Hello! I can track an order or prepare a refund."))
    if "prepare_refund" in tools:  # refunds agent
        return reply(call("check_refund_eligibility", order_id=order_id) if order_id else call("list_refunds"))
    return reply(call("get_order", order_id=order_id) if order_id else call("list_orders"))


def _after_tool(tools: set[str], messages: list[dict[str, Any]], result: dict[str, Any]) -> list[dict[str, Any]]:
    output = _plain(result["content"])
    if result.get("is_error") or "ask_refunds_agent" in tools:
        return text(output if output.startswith("[stub]") else f"[stub] {output}")
    used = next(block["name"] for block in messages[-2]["content"] if block["type"] == "tool_use")
    data = json.loads(output)
    # Specialists get a single request, so it is always the first message.
    french = bool(FRENCH.search(_plain(messages[0]["content"])))
    if used == "check_refund_eligibility":
        refundable = [item["id"] for item in data["items"] if item["refundable"]]
        if refundable:
            return call("prepare_refund", order_id=data["order_id"], item_ids=refundable, reason="Customer request")
        reasons = "; ".join(f"{item['name']}: {item['reason_not_refundable']}" for item in data["items"])
        return text(f"[stub] {'Aucun article remboursable.' if french else 'No refundable item.'} {reasons}")
    if used == "prepare_refund":
        amount, items = f"{data['amount_cents'] / 100:.2f} EUR", ", ".join(data["items"])
        if french:
            return text(
                f"[stub] Remboursement {data['id']} de {amount} préparé ({items})."
                " Il attend votre confirmation sur le site."
            )
        return text(
            f"[stub] Refund {data['id']} of {amount} prepared ({items})."
            " It is waiting for your confirmation on the website."
        )
    if used == "get_order":
        items = ", ".join(item["name"] for item in data["items"])
        if french:
            return text(f"[stub] Commande {data['id']} : {data['status']}. Articles : {items}.")
        return text(f"[stub] Order {data['id']}: {data['status']}. Items: {items}.")
    rows = data.get("orders") or data.get("refunds") or []
    listed = "; ".join(f"{row['id']} ({row['status']})" for row in rows)
    return text(f"[stub] {listed or ('Aucun résultat.' if french else 'No results.')}")
