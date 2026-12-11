"""Outbound HTTP transport with Tenacity retry backoff for 429 and transient 5xx responses."""

import asyncio
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})
_HTTP_CLIENT_ERROR_MIN = 400
_HTTP_TOO_MANY_REQUESTS = 429
_MAX_RETRY_AFTER_SECONDS = 30.0


class RetryableUpstreamError(Exception):
    """Raised on HTTP 429, 502/503/504, or transient transport errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds


class NonRetryableUpstreamError(Exception):
    """Raised immediately on non-transient HTTP error responses."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    # Cap upstream header delays so a single rogue Retry-After cannot stall worker capacity.
    return max(0.0, min(parsed, _MAX_RETRY_AFTER_SECONDS))


class _RetryAfterOrExponentialWait:
    """Honor numeric Retry-After when present, otherwise use bounded exponential jitter."""

    def __init__(self, initial: float = 1.0, max_wait: float = _MAX_RETRY_AFTER_SECONDS) -> None:
        self._fallback = wait_exponential_jitter(multiplier=initial, max=max_wait)
        self._max_wait = max_wait

    def __call__(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exc, RetryableUpstreamError) and exc.retry_after_seconds is not None:
            return min(exc.retry_after_seconds, self._max_wait)
        return self._fallback(retry_state)


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    max_attempts: int = 4,
    base_wait: float = 1.0,
    max_wait: float = _MAX_RETRY_AFTER_SECONDS,
    sleep: Any = asyncio.sleep,
    **kwargs: Any,
) -> httpx.Response:
    """Execute an HTTP request with retry backoff on 429, transient 5xx/529, and network errors."""
    retrying = AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=_RetryAfterOrExponentialWait(initial=base_wait, max_wait=max_wait),
        retry=retry_if_exception_type(
            (RetryableUpstreamError, httpx.TransportError, httpx.TimeoutException)
        ),
        reraise=True,
        sleep=sleep,
    )

    async for attempt in retrying:
        with attempt:
            response = await client.request(method, url, **kwargs)
            if response.status_code == _HTTP_TOO_MANY_REQUESTS:
                retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                raise RetryableUpstreamError(
                    f"Rate limited (429) from {url}",
                    status_code=_HTTP_TOO_MANY_REQUESTS,
                    retry_after_seconds=retry_after,
                )
            if response.status_code in _RETRYABLE_STATUS_CODES:
                raise RetryableUpstreamError(
                    f"Transient server error ({response.status_code}) from {url}",
                    status_code=response.status_code,
                )
            if response.status_code >= _HTTP_CLIENT_ERROR_MIN:
                raise NonRetryableUpstreamError(
                    f"Non-retryable error ({response.status_code}) from {url}: {response.text[:300]}",
                    status_code=response.status_code,
                )
            return response

    raise RuntimeError("Retry loop exited unexpectedly")
