import time

import jwt
import pytest
from pydantic import ValidationError

from shop_assistant.auth import (
    AGENT_SCOPES,
    ORCHESTRATOR,
    ORDERS_AGENT,
    REFUNDS_AGENT,
    SHOP_MCP,
    AuthError,
    delegate,
    issue_user_token,
    verify,
)
from shop_assistant.config import Settings


def customer(settings):
    return verify(settings, issue_user_token(settings, "alice", "customer"), ORCHESTRATOR)


def test_token_is_only_valid_for_its_audience(settings):
    token = issue_user_token(settings, "alice", "customer")
    with pytest.raises(AuthError):
        verify(settings, token, SHOP_MCP)


def test_delegation_keeps_the_user_and_never_adds_scopes(settings):
    user = customer(settings)
    first = verify(
        settings,
        delegate(settings, user, actor=ORCHESTRATOR, audience=ORDERS_AGENT, allowed=AGENT_SCOPES[ORDERS_AGENT]),
        ORDERS_AGENT,
    )
    assert first.subject == "alice"
    assert first.scopes == {"orders:read"}  # not orders:read_any, which a customer lacks

    # Asking for more on the next hop changes nothing.
    second = verify(
        settings,
        delegate(settings, first, actor=ORDERS_AGENT, audience=SHOP_MCP, allowed=frozenset({"orders:read", "refunds:approve"})),
        SHOP_MCP,
    )
    assert second.scopes == {"orders:read"}
    assert second.actors == (ORDERS_AGENT, ORCHESTRATOR)
    assert second.expires_at <= user.expires_at


@pytest.mark.parametrize("agent", [ORDERS_AGENT, REFUNDS_AGENT])
def test_no_agent_may_release_money(agent):
    assert not AGENT_SCOPES[agent] & {"refunds:confirm", "refunds:approve"}


def test_forged_and_expired_tokens_are_rejected(settings):
    claims = jwt.decode(issue_user_token(settings, "alice", "customer"), options={"verify_signature": False})
    forged = jwt.encode(claims, "x" * 40, algorithm="HS256")
    unsigned = jwt.encode(claims, None, algorithm="none")
    expired = jwt.encode({**claims, "exp": int(time.time()) - 1}, settings.jwt_secret, algorithm="HS256")
    for token in (forged, unsigned, expired, "garbage"):
        with pytest.raises(AuthError):
            verify(settings, token, ORCHESTRATOR)


def test_a_short_secret_is_refused():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, jwt_secret="short")
