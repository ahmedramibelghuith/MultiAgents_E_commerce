# Multi-agent customer service assistant for e-commerce

**English** | [Français](README.fr.md)

A customer asks where an order is, or wants a refund. An orchestrator agent understands the request and hands it to a specialist agent, which queries the shop with permissions limited to that customer.

**The model can prepare a refund, but never pay it.** Payment requires a click from the customer and, above a limit, approval from support. The server enforces this rule, not the prompt.

Technologies: Python, Claude on Amazon Bedrock, MCP (Model Context Protocol), A2A (Agent2Agent), FastAPI, SQLite, Docker.

![Demo page, in French: the prepared refund is waiting for the customer's confirmation](docs/demo.png)

## Architecture

![Diagram: the user talks to the orchestrator, which delegates to the orders and refunds agents. Clicks go through the website API, with no model involved. All data access goes through the MCP server.](docs/architecture.svg)

The website API and the orchestrator run in the same service, but follow two separate paths with different tokens.

| Service | Port | Role |
|---|---|---|
| `orchestrator` | 8000 | Public API, demo web page, conversation with the user |
| `orders-agent` | 8001 | Looks up orders, read-only |
| `refunds-agent` | 8002 | Checks refund eligibility and prepares refunds |
| `shop-mcp` | 8100 | Only access to the data: checks permissions and applies the rules |

## Getting started

`stub` mode, the default in `.env.example`, replaces Claude with fixed rules. It runs the whole project without an AWS account, but doesn't show the quality of the answers.

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_urlsafe(48))"   # copy into JWT_SECRET
docker compose up --build
```

Then open <http://127.0.0.1:8000>.

Without Docker (Python 3.10 or later):

```bash
python3 -m venv .venv && . .venv/bin/activate   # Debian/Ubuntu: requires the python3-venv package
pip install -e ".[dev]"
shop-assistant all
```

### Demo scenario

The demo page and the `stub` answers are in French, but you can write in English. Claude answers in the language you use.

1. As Alice: "Where is my order ORD-1002?"
2. "I want a refund for ORD-1001, the headphones are broken." A confirmation button appears. Nothing is paid before the click.
3. "Refund for ORD-1004, the screen has dead pixels." Once confirmed, the amount is over €100, so the request goes to support.
4. As Sam (support): approve or reject the request.
5. As Bob: ask for Alice's order ORD-1001. It can't be found.

`shop-assistant audit` then shows who did what, through which agent, and what was refused. With Docker: `docker compose exec shop-mcp shop-assistant audit`.

### Using Claude on Bedrock

1. Request access to the model in the Amazon Bedrock console.
2. Allow `bedrock:InvokeModel` on the model and its inference profile.
3. Provide AWS credentials (profile, environment variables or IAM role). With Docker Compose, export them in the terminal.
4. Set `LLM_PROVIDER=bedrock` in `.env`.

| Need | `BEDROCK_MODEL_ID` |
|---|---|
| Default | `global.anthropic.claude-opus-5-6` |
| Processing in the EU | `eu.anthropic.claude-opus-5-5`, with `BEDROCK_FALLBACK_MODEL_ID` empty |

Claude Opus 5.6 requires 30-day data retention on the AWS account and has no European inference profile. If one of the model's safety filters declines a request, the SDK retries it with the model in `BEDROCK_FALLBACK_MODEL_ID`.

## Access control

Every call between services carries a new JWT that holds the user, the target service, the chain of agents in between and the permissions.

- **Permissions can only shrink.** An agent gets the intersection of the user's permissions and those defined for the agent.
- **A token works for one service only.** The browser's token is rejected by the agents and by the MCP server.
- **Identity comes from the token**, never from an argument chosen by the model.

| Permission | Customer | Support | Orders agent | Refunds agent |
|---|:-:|:-:|:-:|:-:|
| Read own orders | ✓ | ✓ | ✓ | ✓ |
| Read all orders | | ✓ | for support | for support |
| Prepare a refund | ✓ | | | for customers |
| Confirm own refund | ✓ | | | |
| Approve a refund | | ✓ | | |

## Action control

| Risk | Protection |
|---|---|
| The model is manipulated, for example by a malicious order note | No agent has permission to pay. The server also refuses any confirmation that comes through an agent |
| Made-up amount | The server computes the amount from the order |
| Double refund | Database transaction and unique index |
| Refund split up to avoid support approval | The limit applies to the total over the last 30 days |
| Forgotten confirmation | The request expires after 30 minutes |
| Probing for other customers' orders | Same answer whether or not the order exists |
| Disputed action | Audit log of successes and refusals |

The limit, the refund period and the confirmation time are set in `.env`.

## Tests

```bash
pytest
```

The tests start the four services on real HTTP ports and replace only the call to Bedrock. One of them simulates a hostile model that tries to pay a refund and read another customer's order. They check the rules and the exchanges between services, not the quality of Claude's answers.

## Code structure

```text
src/shop_assistant/
├── auth.py            tokens, roles, delegation
├── llm.py             Bedrock client and shared tool loop
├── stub_llm.py        offline stand-in for the model
├── mcp_client.py      calls to the MCP server
├── mcp_server/        MCP tools, business rules, audit
├── agents/            specialist agents served over A2A
└── orchestrator/      API, A2A delegation, web page
```

## License

[MIT](LICENSE)
