"""Settings, read from the environment or from a .env file."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=False, extra="ignore")

    # Access control. No default on purpose: a guessable secret would let anyone forge tokens.
    jwt_secret: str = Field(min_length=32)
    demo_login: bool = False

    # Model
    llm_provider: Literal["bedrock", "stub"] = "bedrock"
    aws_region: str = "us-east-1"
    aws_profile: str | None = None
    bedrock_model_id: str = "global.anthropic.claude-opus-5-6"
    bedrock_fallback_model_id: str = "global.anthropic.claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # Services
    bind_host: str = "127.0.0.1"
    orchestrator_port: int = 8000
    orders_agent_url: str = "http://127.0.0.1:8001"
    refunds_agent_url: str = "http://127.0.0.1:8002"
    mcp_url: str = "http://127.0.0.1:8100/mcp"
    db_path: str = "data/shop.db"

    # Business rules
    auto_refund_limit_cents: int = Field(default=10_000, ge=0)
    refund_window_days: int = Field(default=30, ge=0)
    confirmation_ttl_minutes: int = Field(default=30, ge=1)
