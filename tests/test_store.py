"""Access and refund rules, without any model or network."""

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from shop_assistant.auth import AGENT_SCOPES, REFUNDS_AGENT, ROLE_SCOPES, STOREFRONT, Principal
from shop_assistant.mcp_server.store import Refused, Store


def principal(subject, role="customer", actors=(STOREFRONT,), scopes=None):
    return Principal(subject, role, scopes or ROLE_SCOPES[role], int(time.time()) + 60, actors)


ALICE, BOB = principal("alice"), principal("bob")
SAM = principal("sam", "support")


def test_customers_only_see_their_own_orders(store):
    assert {order["id"] for order in store.list_orders(BOB)} == {"ORD-2001"}
    with pytest.raises(Refused):
        store.list_orders(BOB, "alice")
    with pytest.raises(Refused) as foreign:
        store.get_order(BOB, "ORD-1001")
    with pytest.raises(Refused) as missing:
        store.get_order(BOB, "ORD-9999")
    assert str(foreign.value) == str(missing.value)  # doesn't reveal which orders exist
    assert store.get_order(SAM, "ORD-1001")["customer_id"] == "alice"


@pytest.mark.parametrize(
    ("order_id", "items", "message"),
    [
        ("ORD-1002", ["1002-1"], "not been delivered"),
        ("ORD-1003", ["1003-1"], "period is over"),
        ("ORD-1004", ["1004-2"], "final sale"),
        ("ORD-1001", ["2001-1"], "not part of order"),
        ("ORD-1001", [], "at least one item"),
        ("ORD-2001", ["2001-1"], "No order"),
    ],
)
def test_refund_rules(store, order_id, items, message):
    with pytest.raises(Refused, match=message):
        store.prepare_refund(ALICE, order_id, items, "broken")
    assert store.list_refunds(ALICE) == []


def test_small_refund_is_paid_once_the_customer_confirms(store):
    refund = store.prepare_refund(ALICE, "ORD-1001", ["1001-1", "1001-1"], "broken")
    assert (refund["status"], refund["amount_cents"]) == ("awaiting_confirmation", 7990)
    with pytest.raises(Refused, match="in progress"):
        store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "again")

    assert store.confirm_refund(ALICE, refund["id"])["status"] == "refunded"
    with pytest.raises(Refused):
        store.confirm_refund(ALICE, refund["id"])
    with pytest.raises(Refused, match="already refunded"):
        store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "again")


def test_large_refund_needs_support(store):
    refund = store.prepare_refund(ALICE, "ORD-1004", ["1004-1"], "dead pixels")
    assert store.confirm_refund(ALICE, refund["id"])["status"] == "pending_approval"
    with pytest.raises(Refused):
        store.decide_refund(ALICE, refund["id"], True)
    approved = store.decide_refund(SAM, refund["id"], True)
    assert (approved["status"], approved["decided_by"]) == ("refunded", "sam")


def test_splitting_refunds_does_not_avoid_approval(settings):
    settings.auto_refund_limit_cents = 8_000
    store = Store(settings)
    store.seed_demo_data()
    first = store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "broken")
    second = store.prepare_refund(ALICE, "ORD-1001", ["1001-2"], "broken")
    assert store.confirm_refund(ALICE, first["id"])["status"] == "refunded"
    assert store.confirm_refund(ALICE, second["id"])["status"] == "pending_approval"


def test_rejected_and_cancelled_refunds_free_their_items(store):
    refund = store.prepare_refund(ALICE, "ORD-1004", ["1004-1"], "x")
    store.cancel_refund(ALICE, refund["id"])
    refund = store.prepare_refund(ALICE, "ORD-1004", ["1004-1"], "x")
    store.confirm_refund(ALICE, refund["id"])
    assert store.decide_refund(SAM, refund["id"], False)["status"] == "rejected"
    store.prepare_refund(ALICE, "ORD-1004", ["1004-1"], "x")


def test_unconfirmed_refund_expires(store, settings):
    refund = store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "x")
    conn = sqlite3.connect(settings.db_path)
    conn.execute("UPDATE refunds SET created_at = '2020-01-01T00:00:00+00:00'")
    conn.commit()
    conn.close()
    with pytest.raises(Refused):
        store.confirm_refund(ALICE, refund["id"])
    assert store.list_refunds(ALICE)[0]["status"] == "expired"
    store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "x")


def test_a_call_through_an_agent_can_never_confirm(store):
    refund = store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "x")
    agent = principal("alice", actors=(REFUNDS_AGENT, "orchestrator"), scopes=AGENT_SCOPES[REFUNDS_AGENT])
    with pytest.raises(Refused, match="not allowed"):
        store.confirm_refund(agent, refund["id"])
    # Even if the scope were granted by mistake, the chain of actors still blocks it.
    over_privileged = principal("alice", actors=(REFUNDS_AGENT, "orchestrator"))
    with pytest.raises(Refused, match="Only a person"):
        store.confirm_refund(over_privileged, refund["id"])


def test_support_cannot_approve_their_own_refund(store):
    refund = store.prepare_refund(ALICE, "ORD-1004", ["1004-1"], "x")
    store.confirm_refund(ALICE, refund["id"])
    with pytest.raises(Refused, match="your own"):
        store.decide_refund(principal("alice", "support"), refund["id"], True)


def test_concurrent_confirmations_pay_once(store):
    refund = store.prepare_refund(ALICE, "ORD-1001", ["1001-1"], "x")

    def confirm(_):
        try:
            return store.confirm_refund(ALICE, refund["id"])["status"]
        except Refused:
            return "refused"

    with ThreadPoolExecutor(8) as pool:
        assert sorted(pool.map(confirm, range(8))) == ["refunded"] + ["refused"] * 7


def test_refusals_are_audited(store):
    with pytest.raises(Refused):
        store.get_order(BOB, "ORD-1001")
    entry = store.audit_entries()[-1]
    assert (entry["subject"], entry["action"], entry["resource"], entry["outcome"]) == (
        "bob", "get_order", "ORD-1001", "refused",
    )
