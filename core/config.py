"""Environment-backed runtime configuration."""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from arq.connections import RedisSettings
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings shared by API, worker, MCP servers, and CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Database URLs (app_user enforces RLS; admin runs Alembic migrations and CLI provisioning)
    database_url: str = Field(
        default="postgresql+asyncpg://app_user:app_password@localhost:5432/escalation_engine"
    )
    database_admin_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/escalation_engine"
    )

    # Redis & Queue
    redis_url: str = Field(default="redis://localhost:6379/0")

    # Security & Webhook Ingress Hardening
    jwt_secret: str = Field(default="dev-change-me-32-byte-internal-mcp-jwt-secret")
    jwt_algorithm: str = Field(default="HS256")
    jwt_ttl_seconds: int = Field(default=300, ge=30, le=3600)
    slack_signing_secret: str = Field(default="dev-slack-signing-secret")
    email_webhook_secret: str = Field(default="dev-email-webhook-secret")
    hmac_tolerance_seconds: int = Field(default=300, ge=0)
    max_webhook_bytes: int = Field(default=262_144, ge=1024)

    # LLM Router & Alternates
    llm_provider_mode: Literal[
        "auto", "openai", "anthropic", "openai_compatible", "deterministic"
    ] = Field(default="auto")
    openai_api_key: str = Field(default="")
    openai_base_url: str = Field(default="")
    primary_llm_model: str = Field(default="gpt-4o-mini")
    anthropic_api_key: str = Field(default="")
    secondary_llm_model: str = Field(default="claude-3-5-sonnet-latest")
    local_llm_base_url: str = Field(default="")
    local_llm_model: str = Field(default="llama3.1:8b")
    llm_timeout_seconds: float = Field(default=12.0, gt=0)
    llm_max_attempts: int = Field(default=2, ge=1, le=10)
    http_max_attempts: int = Field(default=4, ge=1, le=10)

    # Streamable HTTP MCP Endpoints
    crm_mcp_url: str = Field(default="http://localhost:8001/mcp")
    github_slack_mcp_url: str = Field(default="http://localhost:8002/mcp")

    # Connector & Dry-Run Mode
    dry_run: bool = Field(default=True)
    github_token: str = Field(default="")
    github_default_repo: str = Field(default="acme-org/support-escalations")
    slack_bot_token: str = Field(default="")
    slack_default_channel: str = Field(default="#escalations")
    fallback_slack_channel: str = Field(default="#triage-fallback")
    fallback_alert_webhook_url: str = Field(default="")

    # Worker Retry & DLQ Policy
    worker_max_tries: int = Field(default=3, ge=1, le=10)
    worker_retry_delays_seconds: tuple[int, ...] = Field(default=(10, 30, 90))

    def retry_delay_for(self, attempt: int) -> float:
        """Return backoff delay in seconds for a 1-indexed job attempt."""
        delays = self.worker_retry_delays_seconds
        index = min(max(attempt - 1, 0), len(delays) - 1)
        return float(delays[index])

    def arq_redis_settings(self) -> RedisSettings:
        """Parse ``redis_url`` into an ``arq.connections.RedisSettings`` instance."""
        parsed = urlparse(self.redis_url)
        db = int(parsed.path.lstrip("/") or "0")
        return RedisSettings(
            host=parsed.hostname or "localhost",
            port=parsed.port or 6379,
            database=db,
            password=parsed.password,
            username=parsed.username,
            ssl=parsed.scheme == "rediss",
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()
