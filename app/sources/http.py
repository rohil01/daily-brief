"""Shared async HTTP client and a GET helper that raises on non-2xx (so retry can classify it)."""

import httpx

from app.config import get_settings

_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        s = get_settings()
        _client = httpx.AsyncClient(
            timeout=s.http_timeout_s,
            headers={"User-Agent": s.user_agent},
            follow_redirects=True,
        )
    return _client


def set_client(c: httpx.AsyncClient | None) -> None:
    """Tests inject an httpx.MockTransport-backed client here."""
    global _client
    _client = c


async def get(url: str, **params) -> httpx.Response:
    resp = await client().get(url, params=params or None)
    resp.raise_for_status()
    return resp


async def close() -> None:
    if _client is not None:
        await _client.aclose()
    set_client(None)
