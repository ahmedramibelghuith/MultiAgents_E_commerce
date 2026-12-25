"""Command line: `python -m shop_assistant <service>`, or `all` to run everything locally."""

import argparse
import json
import logging
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit

import uvicorn

from .agents.definitions import specialists
from .agents.specialist import create_app as create_agent_app
from .auth import ORCHESTRATOR, ORDERS_AGENT, REFUNDS_AGENT, SHOP_MCP
from .config import Settings
from .llm import create_llm
from .mcp_server.server import create_app as create_mcp_app
from .mcp_server.store import Store
from .orchestrator.app import create_app as create_orchestrator_app

SERVICES = [SHOP_MCP, ORDERS_AGENT, REFUNDS_AGENT, ORCHESTRATOR]


def serve(service: str, settings: Settings) -> None:
    if service == SHOP_MCP:
        store = Store(settings)
        if settings.demo_login:
            store.seed_demo_data()
        app, port = create_mcp_app(settings, store), urlsplit(settings.mcp_url).port
    elif service == ORCHESTRATOR:
        urls = {name: spec.url for name, spec in specialists(settings).items()}
        app, port = create_orchestrator_app(settings, create_llm(settings), urls), settings.orchestrator_port
    else:
        spec = specialists(settings)[service]
        app, port = create_agent_app(spec, settings, create_llm(settings)), urlsplit(spec.url).port
    uvicorn.run(app, host=settings.bind_host, port=port or 80)


def serve_all(settings: Settings) -> int:
    # Stop the services on SIGTERM too, not only on Ctrl+C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    processes = [subprocess.Popen([sys.executable, "-m", "shop_assistant", name]) for name in SERVICES]
    print(f"Open http://127.0.0.1:{settings.orchestrator_port} (Ctrl+C to stop)")
    try:
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        return 1  # one service stopped: stop the others too
    except KeyboardInterrupt:
        return 0
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(prog="shop-assistant", description=__doc__)
    parser.add_argument("command", choices=[*SERVICES, "all", "audit"])
    command = parser.parse_args().command
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    settings = Settings()
    if command == "all":
        sys.exit(serve_all(settings))
    if command == "audit":
        for entry in Store(settings).audit_entries():
            print(json.dumps(entry, ensure_ascii=False))
        return
    serve(command, settings)


if __name__ == "__main__":
    main()
