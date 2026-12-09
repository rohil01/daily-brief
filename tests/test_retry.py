import httpx
import openai
import pytest
from tenacity import RetryCallState

from app.retry import backoff_wait, is_transient, retry_after_s, retry_count, transient_retry
from app.sources import http


def _status_error(code: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    req = httpx.Request("GET", "https://x")
    return httpx.HTTPStatusError("err", request=req, response=httpx.Response(code, headers=headers, request=req))


def test_transient_classification():
    assert is_transient(httpx.ConnectTimeout("t"))
    assert is_transient(_status_error(503))
    assert is_transient(_status_error(429))
    assert not is_transient(_status_error(404))
    assert not is_transient(_status_error(401))
    assert not is_transient(ValueError("bad json"))
    assert is_transient(Exception("[503] Service Unavailable from upstream endpoint"))


@pytest.fixture
def mock_http():
    calls = []

    def install(statuses: list[int]):
        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url)
            return httpx.Response(statuses[min(len(calls) - 1, len(statuses) - 1)], text="ok")

        http.set_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        return calls

    yield install
    http.set_client(None)


@transient_retry
async def fetch_thing():
    return (await http.get("https://example.com/thing")).text


async def test_retries_503_then_succeeds(mock_http):
    calls = mock_http([503, 503, 200])
    counts: dict = {}
    retry_count.set(counts)
    assert await fetch_thing() == "ok"
    assert len(calls) == 3
    assert counts == {"fetch_thing": 2}


async def test_404_is_not_retried(mock_http):
    calls = mock_http([404])
    with pytest.raises(httpx.HTTPStatusError):
        await fetch_thing()
    assert len(calls) == 1


async def test_gives_up_after_max_attempts(mock_http):
    calls = mock_http([503])
    with pytest.raises(httpx.HTTPStatusError):
        await fetch_thing()
    assert len(calls) == 4


def test_retry_after_raises_the_wait(monkeypatch):
    monkeypatch.setenv("RETRY_MAX_WAIT_S", "10")
    monkeypatch.setenv("RETRY_MULTIPLIER_S", "0.01")
    from app.config import get_settings
    get_settings.cache_clear()
    try:
        exc = _status_error(429, {"retry-after": "3"})
        assert retry_after_s(exc) == 3.0
        state = RetryCallState(retry_object=None, fn=None, args=(), kwargs={})
        state.attempt_number = 1
        state.set_exception((type(exc), exc, None))
        assert 3.0 <= backoff_wait(state) <= 10
    finally:
        get_settings.cache_clear()


async def test_llm_transient_error_retried_then_auth_error_falls_back(script, monkeypatch):
    from app.domain.models import ToneChoice
    from app.llm import router
    from app.llm.structured import call_structured

    req = httpx.Request("POST", "https://api.openai.com")
    overloaded = openai.InternalServerError("overloaded", response=httpx.Response(503, request=req), body=None)
    script.failures["openai"] = [overloaded, overloaded]
    result = await call_structured(ToneChoice, [], None)
    assert result.skill == "casual"
    assert [p for p, _ in script.calls] == ["openai"] * 3  # 2 transient failures + success

    auth = openai.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None)
    script.calls.clear()
    script.failures["openai"] = [auth]
    with pytest.raises(openai.AuthenticationError):  # one provider: the error propagates to the caller
        await call_structured(ToneChoice, [], None)
    assert [p for p, _ in script.calls] == ["openai"]  # no retry on 401

    # a second provider with a key is discovered as a fallback: no retry on 401, straight to it
    monkeypatch.setattr(router, "available_providers", lambda: ["openai", "backup"])
    script.calls.clear()
    script.failures["openai"] = [auth]
    result = await call_structured(ToneChoice, [], None)
    assert [p for p, _ in script.calls] == ["openai", "backup"]


async def test_ttl_cache_drops_expired_and_caps_size():
    from app.cache import ttl_cache

    ttl = [60]

    @ttl_cache(lambda: ttl[0], max_entries=3)
    async def double(x):
        return x * 2

    for i in range(5):
        await double(i)
    assert await double(4) == 8  # cache hit
    store = double.cache_clear.__self__
    assert list(store) == [((2,), ()), ((3,), ()), ((4,), ())]  # oldest evicted past the cap
    ttl[0] = 0
    await double(9)  # entries written with ttl 0 expire at once; the next write purges them
    await double(10)
    assert ((9,), ()) not in store
