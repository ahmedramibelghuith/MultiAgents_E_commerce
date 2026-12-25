"""MCP server: the only way to reach shop data, for agents and for the website alike."""

from typing import Annotated, Any, Literal

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from urllib.parse import urlsplit

from ..auth import SHOP_MCP, AuthError, Principal, decode
from ..config import Settings
from .store import Refused, Store

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)
PAYS = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False)

OrderId = Annotated[str, Field(description="Order number, for example ORD-1001", max_length=40)]
RefundId = Annotated[str, Field(description="Refund number, for example RF-0123456789AB", max_length=40)]
RefundStatus = Literal[
    "awaiting_confirmation", "pending_approval", "refunded", "rejected", "cancelled", "expired"
]


class JwtVerifier:
    """Accepts only tokens minted for this server."""

    def __init__(self, settings: Settings):
        self.settings = settings

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            claims = decode(self.settings, token, SHOP_MCP)
        except AuthError:
            return None
        principal = Principal.from_claims(claims)
        return AccessToken(
            token=token,
            client_id=principal.actors[0] if principal.actors else principal.subject,
            scopes=sorted(principal.scopes),
            expires_at=principal.expires_at,
            subject=principal.subject,
            claims=claims,
        )


def _caller() -> Principal:
    """The user behind the call. It comes from the token, never from a tool argument."""
    token = get_access_token()
    if token is None or token.claims is None:
        raise ToolError("Not authenticated.")
    return Principal.from_claims(token.claims)


def create_app(settings: Settings, store: Store) -> Starlette:
    server = MCPServer(
        name=SHOP_MCP,
        token_verifier=JwtVerifier(settings),
        auth=AuthSettings(
            issuer_url="https://auth.shop-assistant.invalid",
            resource_server_url=settings.mcp_url,
            validate_token_resource=False,  # JwtVerifier checks the audience itself
        ),
    )

    def run(operation: Any, *args: Any) -> Any:
        try:
            return operation(_caller(), *args)
        except Refused as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(annotations=READ)
    def list_orders(
        customer_id: Annotated[
            str | None,
            Field(description="Support staff only: whose orders to list. Omit for the current user.", max_length=40),
        ] = None,
    ) -> dict[str, Any]:
        """List a customer's recent orders with their status and total, newest first."""
        return {"orders": run(store.list_orders, customer_id)}

    @server.tool(annotations=READ)
    def get_order(order_id: OrderId) -> dict[str, Any]:
        """Get one order: status, dates, items, carrier and tracking number."""
        return run(store.get_order, order_id)

    @server.tool(annotations=READ)
    def check_refund_eligibility(order_id: OrderId) -> dict[str, Any]:
        """Tell, for each item of an order, whether it can be refunded, for how much, or why not."""
        return run(store.check_refund_eligibility, order_id)

    @server.tool(annotations=WRITE)
    def prepare_refund(
        order_id: OrderId,
        item_ids: Annotated[
            list[str], Field(description="Ids of the items to refund, from check_refund_eligibility", max_length=50)
        ],
        reason: Annotated[str, Field(description="The customer's reason, in their words", max_length=500)],
    ) -> dict[str, Any]:
        """Prepare a refund for the customer to confirm.

        This pays nothing. The website then shows a confirmation button to the customer, and
        large refunds also need approval by support staff. The amount is computed by the shop.
        """
        return run(store.prepare_refund, order_id, item_ids, reason)

    @server.tool(annotations=READ)
    def list_refunds(
        status: Annotated[RefundStatus | None, Field(description="Only refunds with this status")] = None,
    ) -> dict[str, Any]:
        """List refund requests with their status and amount, newest first."""
        return {"refunds": run(store.list_refunds, status)}

    @server.tool(annotations=PAYS)
    def confirm_refund(refund_id: RefundId) -> dict[str, Any]:
        """Website only: record the customer's own confirmation of a prepared refund."""
        return run(store.confirm_refund, refund_id)

    @server.tool(annotations=WRITE)
    def cancel_refund(refund_id: RefundId) -> dict[str, Any]:
        """Website only: drop a prepared refund that the customer has not confirmed."""
        return run(store.cancel_refund, refund_id)

    @server.tool(annotations=PAYS)
    def decide_refund(refund_id: RefundId, approve: bool) -> dict[str, Any]:
        """Website only: support staff approve or reject a refund above the automatic limit."""
        return run(store.decide_refund, refund_id, approve)

    @server.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    return server.streamable_http_app(
        json_response=True,
        stateless_http=True,
        # Accept only the host name that clients are configured to use.
        transport_security=TransportSecuritySettings(allowed_hosts=[urlsplit(settings.mcp_url).netloc]),
    )
