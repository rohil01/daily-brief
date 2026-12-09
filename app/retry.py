"""One transient-error retry policy for every tool/HTTP call and every LLM call.

Exponential backoff with full jitter; only transient failures are retried
(network/timeouts, 408/425/429/5xx, provider rate-limit/overload errors).
"""

import functools
import logging
import re
from collections.abc import Callable
from contextvars import ContextVar

import httpx
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from app.config import get_settings
from app.logs import log

logger = logging.getLogger("retry")

TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504, 529}
_TRANSIENT_NAME = re.compile(
    r"RateLimit|Overloaded|Timeout|Connection|ServiceUnavailable|InternalServer|ServerError"
)
_STATUS_IN_MSG = re.compile(r"\b(408|425|429|500|502|503|504|529)\b")

# Tool-call retries in the current request, shown in the usage panel.
retry_count: ContextVar[dict[str, int] | None] = ContextVar("retry_count", default=None)


def _status_of(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    return getattr(resp, "status_code", None) if resp is not None else None


def is_transient(exc: BaseException) -> bool:
    """True for failures worth retrying. Auth, bad-request and validation errors are not."""
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)):
        return True
    status = _status_of(exc)
    if status is not None:
        return status in TRANSIENT_STATUS
    if _TRANSIENT_NAME.search(type(exc).__name__):
        return True
    # Some SDKs raise plain exceptions with the status only in the message; keep for any provider added later.
    return bool(_STATUS_IN_MSG.search(str(exc)[:200]))


def retry_after_s(exc: BaseException | None) -> float:
    """Server's Retry-After hint (seconds) on 429/503, else 0."""
    resp = getattr(exc, "response", None)
    if resp is None or _status_of(exc) not in (429, 503):
        return 0.0
    try:
        return float(resp.headers.get("retry-after", 0))
    except (TypeError, ValueError):
        return 0.0


def backoff_wait(state: RetryCallState) -> float:
    """Full-jitter exponential backoff, raised to Retry-After when given, capped at retry_max_wait_s."""
    s = get_settings()
    jitter = wait_random_exponential(multiplier=s.retry_multiplier_s, max=s.retry_max_wait_s)(state)
    hint = retry_after_s(state.outcome.exception() if state.outcome else None)
    return min(max(jitter, hint), s.retry_max_wait_s)


def _before_sleep(state: RetryCallState) -> None:
    exc = state.outcome.exception() if state.outcome else None
    name = getattr(state.fn, "__name__", "call")
    counts = retry_count.get()
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1
    log(logger, "retrying", logging.WARNING, call=name, attempt=state.attempt_number,
        error=type(exc).__name__, sleep_s=round(state.upcoming_sleep, 2))


def transient_retry(fn: Callable) -> Callable:
    """Decorator for async tool/HTTP calls."""

    @functools.wraps(fn)
    async def wrapper(*args, **kwargs):
        s = get_settings()
        retrying = AsyncRetrying(
            retry=retry_if_exception(is_transient),
            stop=stop_after_attempt(s.retry_attempts),
            wait=backoff_wait,
            before_sleep=_before_sleep,
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                attempt.retry_state.fn = fn
                return await fn(*args, **kwargs)

    return wrapper


def llm_retry_kwargs() -> dict:
    """Arguments for Runnable.with_retry so LLM calls share the same policy."""
    s = get_settings()
    return {
        "retry_if_exception_type": is_transient,
        "wait_exponential_jitter": s.retry_max_wait_s > 0,
        "exponential_jitter_params": {
            "initial": s.retry_multiplier_s,
            "max": s.retry_max_wait_s,
            "jitter": s.retry_multiplier_s,
        },
        "stop_after_attempt": s.retry_attempts,
    }
