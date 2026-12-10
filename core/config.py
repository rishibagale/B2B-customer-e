"""Environment-backed runtime configuration."""

import json
from functools import lru_cache
from typing import Annotated, Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlsplit, urlunsplit

from arq.connections import RedisSettings
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def normalize_async_database_url(raw_url: str) -> str:
    """Coerce postgres:// or postgresql:// URLs and sslmode params for asyncpg."""
    value = raw_url.strip()
    if not value:
        return value
    if value.startswith("postgres://"):
        value = "postgresql+asyncpg://" + value.removeprefix("postgres://")
    elif value.startswith("postgresql://"):
        value = "postgresql+asyncpg://" + value.removeprefix("postgresql://")

    if not value.startswith("postgresql+asyncpg://"):
        return value

    parts = urlsplit(value)
    if not parts.query:
        return value

    query_items = parse_qsl(parts.query, keep_blank_values=True)
    cleaned: list[tuple[str, str]] = []
    has_ssl = any(k == "ssl" for k, _ in query_items)
    for k, v in query_items:
        if k == "sslmode":
            # asyncpg rejects libpq's sslmode parameter and expects ssl=require instead.
            if v.lower() in ("require", "verify-ca", "verify-full") and not has_ssl:
                cleaned.append(("ssl", "require"))
                has_ssl = True
            continue
        cleaned.append((k, v))

    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(cleaned), parts.fragment))


class Settings(BaseSettings):
    """Typed environment settings shared by API, worker, MCP servers, and CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    log_level: str = Field(default="INFO")

    database_url: str = Field(
        default="postgresql+asyncpg://app_user:app_password@localhost:5432/escalation_engine"
    )
    database_admin_url: str = Field(default="")

    redis_url: str = Field(default="redis://localhost:6379/0")

    jwt_secret: str = Field(default="dev-change-me-32-byte-internal-mcp-jwt-secret")
    jwt_algorithm: str = Field(default="HS256")
    jwt_ttl_seconds: int = Field(default=300, ge=30, le=3600)
    slack_signing_secret: str = Field(default="dev-slack-signing-secret")
    email_webhook_secret: str = Field(default="dev-email-webhook-secret")
    hmac_tolerance_seconds: int = Field(default=300, ge=0)
    max_webhook_bytes: int = Field(default=262_144, ge=1024)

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

    crm_mcp_url: str = Field(default="http://localhost:8001/mcp")
    github_slack_mcp_url: str = Field(default="http://localhost:8002/mcp")

    dry_run: bool = Field(default=True)
    public_demo_mode: bool = Field(default=True)
    demo_rate_limit_per_minute: int = Field(default=10, ge=1, le=120)
    cors_allow_origins: Annotated[list[str], NoDecode] = Field(
        default=[
            "https://rishibagale.github.io",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:5500",
            "http://127.0.0.1:5500",
        ]
    )
    github_token: str = Field(default="")
    github_default_repo: str = Field(default="acme-org/support-escalations")
    slack_bot_token: str = Field(default="")
    slack_default_channel: str = Field(default="#escalations")
    fallback_slack_channel: str = Field(default="#triage-fallback")
    fallback_alert_webhook_url: str = Field(default="")

    worker_max_tries: int = Field(default=3, ge=1, le=10)
    worker_retry_delays_seconds: tuple[int, ...] = Field(default=(10, 30, 90))

    @field_validator("database_url", "database_admin_url", mode="before")
    @classmethod
    def _coerce_database_url(cls, raw_value: str) -> str:
        if not isinstance(raw_value, str):
            return raw_value
        return normalize_async_database_url(raw_value)

    @field_validator("cors_allow_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, raw_value: object) -> object:
        if isinstance(raw_value, str):
            stripped = raw_value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                return json.loads(stripped)
            return [origin.strip().rstrip("/") for origin in stripped.split(",") if origin.strip()]
        return raw_value

    @property
    def effective_admin_database_url(self) -> str:
        """Return admin URL when set, otherwise fall back to coerced database_url."""
        return self.database_admin_url or self.database_url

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
