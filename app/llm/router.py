"""LLM router over every configured provider (today only OpenAI; see `Provider` in app/config.py).

Order: the requested provider (or LLM_PROVIDER), then every other provider that has a key, so adding a
provider to config makes it a fallback automatically. With one provider, its errors propagate to the caller.
Each provider gets the shared transient-retry policy; when its retries are exhausted (or it
fails non-transiently, e.g. bad key) the next provider takes over via with_fallbacks.
"""

import functools
from collections.abc import Callable

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.config import Provider, get_settings
from app.retry import llm_retry_kwargs

# Test seam: tests replace this with a function returning a scripted fake model.
model_factory: Callable[[Provider], BaseChatModel] | None = None


def available_providers() -> list[Provider]:
    return get_settings().available_providers


def provider_order(requested: str | None) -> list[Provider]:
    providers = available_providers()
    if requested in providers:
        providers.remove(requested)
        providers.insert(0, requested)
    return providers


def build_model(provider: Provider) -> BaseChatModel:
    if model_factory is not None:
        return model_factory(provider)
    return _cached_model(provider)


@functools.cache
def _cached_model(provider: Provider) -> BaseChatModel:
    # One client per provider for the process: reuses its HTTP connection pool across calls.
    s = get_settings()
    return init_chat_model(s.model_for(provider), model_provider=provider, temperature=0.3,
                           api_key=s.key_for(provider).get_secret_value(),
                           max_retries=0, timeout=s.llm_timeout_s)  # our retry policy only, no double retry


def routed(requested: str | None, schema: type | None = None) -> Runnable:
    """A runnable over all available providers: retry each, then fall back to the next.

    With `schema`, each model returns a validated Pydantic object (structured output).
    """
    order = provider_order(requested)
    if not order:
        raise RuntimeError("no LLM provider available")
    chain = []
    for provider in order:
        model = build_model(provider)
        runnable = model.with_structured_output(schema) if schema else model
        chain.append(runnable.with_retry(**llm_retry_kwargs()).with_config(run_name=provider))
    return chain[0].with_fallbacks(chain[1:]) if len(chain) > 1 else chain[0]
