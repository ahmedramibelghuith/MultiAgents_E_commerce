"""Runs the four services on real local ports. Only the call to Bedrock is replaced."""

import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import httpx2
import pytest
import uvicorn
from anthropic import AsyncAnthropicBedrock

from shop_assistant import stub_llm
from shop_assistant.agents.definitions import specialists
from shop_assistant.agents.specialist import create_app as create_agent_app
from shop_assistant.config import Settings
from shop_assistant.mcp_server.server import create_app as create_mcp_app
from shop_assistant.mcp_server.store import Store
from shop_assistant.orchestrator.app import create_app as create_orchestrator_app


def free_ports(count: int) -> list[int]:
    sockets = [socket.create_server(("127.0.0.1", 0)) for _ in range(count)]
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


def make_settings(tmp_path, **overrides) -> Settings:
    api, orders, refunds, mcp = free_ports(4)
    values = {
        "jwt_secret": "test-secret-" * 4,
        "llm_provider": "stub",
        "demo_login": True,
        "orchestrator_port": api,
        "orders_agent_url": f"http://127.0.0.1:{orders}",
        "refunds_agent_url": f"http://127.0.0.1:{refunds}",
        "mcp_url": f"http://127.0.0.1:{mcp}/mcp",
        "db_path": str(tmp_path / "shop.db"),
    }
    return Settings(_env_file=None, **{**values, **overrides})


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def store(settings) -> Store:
    store = Store(settings)
    store.seed_demo_data()
    return store


@dataclass
class Model:
    """The fake model. Tests can replace `respond` to script what the model does."""

    respond: Callable[[httpx2.Request], httpx2.Response] = stub_llm.respond
    requests: list[httpx2.Request] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.respond(request)

    def client(self) -> AsyncAnthropicBedrock:
        return AsyncAnthropicBedrock(
            aws_region="us-east-1",
            api_key="test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle)),
        )


@dataclass
class Stack:
    settings: Settings
    store: Store
    model: Model
    api: httpx2.Client

    def login(self, user: str) -> dict[str, str]:
        token = self.api.post("/auth/demo-login", json={"user": user}).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def chat(self, headers: dict[str, str], message: str, conversation_id: str | None = None):
        return self.api.post(
            "/chat", headers=headers, json={"message": message, "conversation_id": conversation_id}
        )


@pytest.fixture
def stack(settings, store) -> Iterator[Stack]:
    model = Model()
    specs = specialists(settings)
    apps = [(create_mcp_app(settings, store), httpx2.URL(settings.mcp_url).port)]
    apps += [
        (create_agent_app(spec, settings, model.client()), httpx2.URL(spec.url).port)
        for spec in specs.values()
    ]
    urls = {name: spec.url for name, spec in specs.items()}
    apps.append((create_orchestrator_app(settings, model.client(), urls), settings.orchestrator_port))

    servers = [
        uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        for app, port in apps
    ]
    threads = [threading.Thread(target=server.run, daemon=True) for server in servers]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 15
    while not all(server.started for server in servers):
        assert time.monotonic() < deadline, "servers did not start"
        time.sleep(0.02)

    with httpx2.Client(base_url=f"http://127.0.0.1:{settings.orchestrator_port}", timeout=30) as api:
        yield Stack(settings, store, model, api)

    for server in servers:
        server.should_exit = True
    for thread in threads:
        thread.join(timeout=10)
