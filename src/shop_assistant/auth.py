"""Identity and access control.

Each hop gets its own short-lived token. A token names the end user (`sub`), the one
service that may accept it (`aud`), the services acting for the user (`act`, as in
RFC 8693), and the scopes. `delegate` can only keep or remove scopes, never add any.
"""

import time
from dataclasses import dataclass
from typing import Any

import jwt
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import Settings

ALGORITHM = "HS256"
ISSUER = "shop-assistant"
USER_TOKEN_TTL = 3600
DELEGATED_TOKEN_TTL = 300

# Service names, used as token audiences and as actors.
ORCHESTRATOR = "orchestrator"
ORDERS_AGENT = "orders-agent"
REFUNDS_AGENT = "refunds-agent"
SHOP_MCP = "shop-mcp"
# Actor for calls made by a click in the storefront, with no model involved.
STOREFRONT = "storefront"

ROLE_SCOPES: dict[str, frozenset[str]] = {
    "customer": frozenset(
        {"chat", "orders:read", "refunds:read", "refunds:prepare", "refunds:confirm"}
    ),
    "support": frozenset(
        {"chat", "orders:read", "orders:read_any", "refunds:read", "refunds:read_any", "refunds:approve"}
    ),
}

# The most each agent may ever hold, whoever the user is. No agent is granted
# refunds:confirm or refunds:approve, so no model can release money.
AGENT_SCOPES: dict[str, frozenset[str]] = {
    ORDERS_AGENT: frozenset({"orders:read", "orders:read_any"}),
    REFUNDS_AGENT: frozenset(
        {"orders:read", "orders:read_any", "refunds:read", "refunds:read_any", "refunds:prepare"}
    ),
}
STOREFRONT_SCOPES = frozenset(
    {"refunds:read", "refunds:read_any", "refunds:confirm", "refunds:approve"}
)


class AuthError(Exception):
    """The token is missing, invalid, expired, or meant for another service."""


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    scopes: frozenset[str]
    expires_at: int
    actors: tuple[str, ...] = ()  # nearest caller first

    @classmethod
    def from_claims(cls, claims: dict[str, Any]) -> "Principal":
        actors: list[str] = []
        act = claims.get("act")
        while act:
            actors.append(act["sub"])
            act = act.get("act")
        return cls(
            subject=claims["sub"],
            role=claims["role"],
            scopes=frozenset(claims["scope"].split()),
            expires_at=claims["exp"],
            actors=tuple(actors),
        )


def _encode(
    settings: Settings,
    *,
    subject: str,
    role: str,
    scopes: frozenset[str],
    audience: str,
    expires_at: int,
    actors: tuple[str, ...] = (),
) -> str:
    claims: dict[str, Any] = {
        "iss": ISSUER,
        "sub": subject,
        "role": role,
        "scope": " ".join(sorted(scopes)),
        "aud": audience,
        "iat": int(time.time()),
        "exp": expires_at,
    }
    act: dict[str, Any] | None = None
    for actor in reversed(actors):
        act = {"sub": actor, **({"act": act} if act else {})}
    if act:
        claims["act"] = act
    return jwt.encode(claims, settings.jwt_secret, algorithm=ALGORITHM)


def issue_user_token(settings: Settings, subject: str, role: str) -> str:
    return _encode(
        settings,
        subject=subject,
        role=role,
        scopes=ROLE_SCOPES[role],
        audience=ORCHESTRATOR,
        expires_at=int(time.time()) + USER_TOKEN_TTL,
    )


def decode(settings: Settings, token: str, audience: str) -> dict[str, Any]:
    try:
        return jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[ALGORITHM],
            audience=audience,
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "aud", "iss", "scope", "role"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(str(exc)) from exc


def verify(settings: Settings, token: str, audience: str) -> Principal:
    return Principal.from_claims(decode(settings, token, audience))


def delegate(
    settings: Settings, principal: Principal, *, actor: str, audience: str, allowed: frozenset[str]
) -> str:
    """Mint a token for the next hop: same user, fewer scopes, never a longer life."""
    return _encode(
        settings,
        subject=principal.subject,
        role=principal.role,
        scopes=principal.scopes & allowed,
        audience=audience,
        expires_at=min(principal.expires_at, int(time.time()) + DELEGATED_TOKEN_TTL),
        actors=(actor, *principal.actors),
    )


def bearer_token(authorization: str | None) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise AuthError("missing bearer token")
    return token


class BearerAuthMiddleware:
    """Rejects any request without a valid token for `audience`, except on public paths."""

    def __init__(self, app: ASGIApp, settings: Settings, audience: str, public_paths: frozenset[str]):
        self.app = app
        self.settings = settings
        self.audience = audience
        self.public_paths = public_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self.public_paths:
            await self.app(scope, receive, send)
            return
        try:
            token = bearer_token(Request(scope).headers.get("authorization"))
            scope["principal"] = verify(self.settings, token, self.audience)
        except AuthError:
            response = JSONResponse(
                {"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)
