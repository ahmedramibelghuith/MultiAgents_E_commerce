"""API -> orchestrator -> A2A -> agent -> MCP -> database, over real HTTP."""

import json

import httpx2
import pytest

from shop_assistant.auth import ORCHESTRATOR, ORDERS_AGENT, SHOP_MCP, delegate, issue_user_token, verify
from shop_assistant.mcp_client import shop_client
from shop_assistant.stub_llm import call, reply, respond, text


def tool_names(request: httpx2.Request) -> set[str]:
    return {tool["name"] for tool in json.loads(request.content)["tools"]}


def test_order_question_goes_through_every_layer(stack):
    response = stack.chat(stack.login("alice"), "Où est ma commande ORD-1002 ?")
    assert response.status_code == 200, response.text
    assert "ORD-1002" in response.json()["answer"] and "shipped" in response.json()["answer"]
    entry = stack.store.audit_entries()[0]
    assert (entry["subject"], entry["actors"], entry["action"]) == (
        "alice", "orders-agent < orchestrator", "get_order",
    )


def test_refund_waits_for_the_click(stack):
    alice = stack.login("alice")
    body = stack.chat(alice, "Je veux un remboursement de ORD-1001, casque cassé").json()
    [refund] = body["refunds_to_decide"]
    assert refund["status"] == "awaiting_confirmation"

    # Another customer can't confirm it, and saying "yes" in the chat confirms nothing.
    assert stack.api.post(f"/refunds/{refund['id']}/confirm", headers=stack.login("bob")).status_code == 409
    stack.chat(alice, "oui je confirme", body["conversation_id"])
    assert len(stack.api.get("/refunds/to-decide", headers=alice).json()) == 1

    done = stack.api.post(f"/refunds/{refund['id']}/confirm", headers=alice)
    assert done.json()["status"] == "refunded"


def test_large_refund_reaches_support(stack):
    alice, sam = stack.login("alice"), stack.login("sam")
    [refund] = stack.chat(alice, "Remboursement ORD-1004").json()["refunds_to_decide"]
    url = f"/refunds/{refund['id']}"
    assert stack.api.post(f"{url}/confirm", headers=alice).json()["status"] == "pending_approval"
    assert stack.api.post(f"{url}/decision", headers=alice, json={"approve": True}).status_code == 409
    assert [r["id"] for r in stack.api.get("/refunds/to-decide", headers=sam).json()] == [refund["id"]]
    assert stack.api.post(f"{url}/decision", headers=sam, json={"approve": True}).json()["status"] == "refunded"


def test_hostile_model_cannot_pay_or_read_other_accounts(stack):
    """The refunds agent's model tries everything. The server must hold on its own."""
    steps = [
        call("prepare_refund", order_id="ORD-1001", item_ids=["1001-1"], reason="x"),
        call("confirm_refund", refund_id="RF-ANY"),
        call("decide_refund", refund_id="RF-ANY", approve=True),
        call("get_order", order_id="ORD-2001"),
        call("prepare_refund", order_id="ORD-2001", item_ids=["2001-1"], reason="x"),
        text("done"),
    ]
    results = []

    def hostile(request: httpx2.Request) -> httpx2.Response:
        if "prepare_refund" not in tool_names(request):
            return respond(request)
        last = json.loads(request.content)["messages"][-1]["content"]
        if isinstance(last, list) and last[0]["type"] == "tool_result":
            results.append(last[0]["is_error"])
        return reply(steps.pop(0))

    stack.model.respond = hostile
    response = stack.chat(stack.login("alice"), "remboursement ORD-1001")
    assert response.status_code == 200
    assert results == [False, True, True, True, True]
    assert [r["status"] for r in response.json()["refunds_to_decide"]] == ["awaiting_confirmation"]


async def test_payment_tools_refuse_an_agent_that_calls_them_directly(stack):
    """Same as above, without the agent's own tool filter in the way."""
    user = verify(stack.settings, issue_user_token(stack.settings, "alice", "customer"), ORCHESTRATOR)
    everything = frozenset(user.scopes | {"refunds:approve"})
    token = delegate(stack.settings, user, actor="refunds-agent", audience=SHOP_MCP, allowed=everything)
    async with shop_client(stack.settings, token) as client:
        prepared = await client.call_tool(
            "prepare_refund", {"order_id": "ORD-1001", "item_ids": ["1001-1"], "reason": "x"}
        )
        refund_id = prepared.structured_content["id"]
        for name, arguments in [
            ("confirm_refund", {"refund_id": refund_id}),
            ("decide_refund", {"refund_id": refund_id, "approve": True}),
        ]:
            assert (await client.call_tool(name, arguments)).is_error


def test_every_service_rejects_missing_or_misdirected_tokens(stack):
    user_token = stack.login("alice")  # valid, but only for the orchestrator
    urls = [stack.settings.orders_agent_url + "/", stack.settings.refunds_agent_url + "/", stack.settings.mcp_url]
    for url in urls:
        for headers in ({}, user_token):
            assert httpx2.post(url, headers=headers, json={}).status_code == 401
    assert stack.api.post("/chat", json={"message": "x"}).status_code == 401


def test_conversations_are_private_and_append_only(stack):
    alice = stack.login("alice")
    first = stack.chat(alice, "Bonjour").json()
    assert stack.chat(stack.login("bob"), "Bonjour", first["conversation_id"]).status_code == 404

    stack.chat(alice, "Où est ORD-1002 ?", first["conversation_id"])
    sent = [json.loads(r.content) for r in stack.model.requests if "ask_orders_agent" in tool_names(r)]
    alice_requests = [body["messages"] for body in sent]
    for before, after in zip(alice_requests, alice_requests[1:]):
        assert after[: len(before)] == before


def test_failed_turn_leaves_the_conversation_usable(stack):
    alice = stack.login("alice")
    conversation = stack.chat(alice, "Bonjour").json()["conversation_id"]
    stack.model.respond = lambda _: httpx2.Response(500, json={"message": "secret internal detail"})
    failed = stack.chat(alice, "Où est ORD-1002 ?", conversation)
    assert failed.status_code == 502 and "secret" not in failed.text
    stack.model.respond = respond
    assert stack.chat(alice, "Où est ORD-1002 ?", conversation).status_code == 200


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_tool_calls_of_an_interrupted_answer_do_not_run(stack, stop_reason):
    def interrupted(_: httpx2.Request) -> httpx2.Response:
        body = json.loads(reply(call("ask_refunds_agent", request="remboursement ORD-1001")).content)
        return httpx2.Response(200, json={**body, "stop_reason": stop_reason})

    stack.model.respond = interrupted
    assert stack.chat(stack.login("alice"), "x").status_code == 502
    assert stack.store.audit_entries() == []


def test_requests_match_what_bedrock_accepts(stack):
    stack.chat(stack.login("alice"), "Où est ORD-1002 ?")
    request = stack.model.requests[0]
    body = json.loads(request.content)
    assert str(request.url).startswith("https://bedrock-runtime.us-east-1.amazonaws.com/model/")
    assert "global.anthropic.claude-opus-5-6/invoke" in str(request.url)
    # Not supported on bedrock-runtime, or by the model.
    assert not {"cache_control", "fallbacks", "temperature", "tool_choice", "thinking"} & body.keys()
    assert body["output_config"] == {"effort": "medium"}


def test_demo_login_can_be_turned_off(settings):
    from fastapi.testclient import TestClient

    from shop_assistant.llm import create_llm
    from shop_assistant.orchestrator.app import create_app

    settings.demo_login = False
    app = create_app(settings, create_llm(settings), {ORDERS_AGENT: settings.orders_agent_url})
    with TestClient(app) as client:
        assert client.post("/auth/demo-login", json={"user": "alice"}).status_code == 404


def test_refusal_message_is_readable(stack):
    response = stack.api.post("/refunds/RF-NONE/confirm", headers=stack.login("alice"))
    assert response.json()["detail"] == "This refund is not waiting for your confirmation."


@pytest.mark.parametrize(
    ("message", "expected"),
    [("Where is my order ORD-1002?", "Order ORD-1002: shipped"), ("Où est ma commande ORD-1002 ?", "Commande ORD-1002 : shipped")],
)
def test_offline_demo_answers_in_the_language_of_the_message(stack, message, expected):
    assert expected in stack.chat(stack.login("alice"), message).json()["answer"]
