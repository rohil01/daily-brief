"""Offline test setup: fixture data, zero retry wait, scripted fake LLMs for two providers."""

import os
import tempfile

# Settings are read from env; set them before any app import.
os.environ.update({
    "MOCK_DATA": "true",
    "ALLOW_NO_LLM": "true",
    "LLM_PROVIDER": "anthropic",
    "ANTHROPIC_API_KEY": "test-key",
    "OPENAI_API_KEY": "test-key",
    "GOOGLE_API_KEY": "",
    "NVIDIA_API_KEY": "",
    "RETRY_MULTIPLIER_S": "0",
    "RETRY_MAX_WAIT_S": "0",
    "CHECKPOINT_DB": os.path.join(tempfile.mkdtemp(), "checkpoints.db"),
    "GUARDRAILS_DISABLED": "",
    "LANGSMITH_TRACING": "false",
})

from collections.abc import Callable  # noqa: E402
from typing import Any  # noqa: E402

import pytest  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.domain.models import (  # noqa: E402
    Answer,
    NewsQuery,
    QueryPlan,
    RankedItem,
    RankedItems,
    ToneChoice,
)
from app.llm import router  # noqa: E402

BRIEF_TEXT = (
    "Good morning. A magnitude 6.1 earthquake struck off the Washington coast and a tsunami watch is in "
    "effect, so check official guidance before heading out [n1]. A wind advisory runs until 10 PM with gusts "
    "near 68 km/h and an 85% chance of rain showers, highs around 9°C [w1]. That matters for your 18:10 flight "
    "to Denver, so leave early and check for delays [c4]. Your day starts with team standup at 09:30 [c1], "
    "then a 1:1 with your manager at 11:00 in Room 4B [c2] and the dentist downtown at 14:00 [c3]. "
) * 2  # ~180 words


def default_responses() -> dict[str, Any]:
    return {
        "QueryPlan": QueryPlan(queries=[NewsQuery(interest="AI startups", q='"AI startups" when:1d')]),
        "RankedItems": RankedItems(items=[
            RankedItem(id="n1", priority="critical", reason="earthquake + tsunami watch near user"),
            RankedItem(id="w1", priority="critical", reason="official wind advisory"),
            RankedItem(id="c4", priority="high", reason="evening flight may be affected"),
            RankedItem(id="zz9", priority="high", reason="invented id, must be dropped"),
            RankedItem(id="c1", priority="normal", reason="standup"),
        ]),
        "ToneChoice": ToneChoice(skill="casual", reason="sounds fun"),
        "Answer": Answer(text="The top story is the 6.1 earthquake off the coast [n1].", cited_ids=["n1"]),
        "text": BRIEF_TEXT,
    }


class ScriptedChat(BaseChatModel):
    """Fake chat model. `script(kind)` returns the response or raises; kind is a schema name or 'text'."""

    script: Callable[[str], Any]
    provider: str = "anthropic"

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = self.script("text")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content=text,
            usage_metadata={"input_tokens": 1000, "output_tokens": 250, "total_tokens": 1250},
            response_metadata={"model_name": get_settings().model_for(self.provider)},
        ))])

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _msgs: self.script(schema.__name__), name=f"structured_{schema.__name__}")


class Script:
    """Per-provider responses; tests can override entries or make a provider fail."""

    def __init__(self):
        self.responses = default_responses()
        self.failures: dict[str, list[BaseException]] = {}  # provider -> exceptions to raise in order
        self.calls: list[tuple[str, str]] = []

    def for_provider(self, provider: str) -> Callable[[str], Any]:
        def respond(kind: str):
            self.calls.append((provider, kind))
            queue = self.failures.get(provider)
            if queue:
                raise queue.pop(0)
            value = self.responses[kind]
            if isinstance(value, BaseException):
                raise value
            return value

        return respond


@pytest.fixture
def script(monkeypatch) -> Script:
    s = Script()
    monkeypatch.setattr(router, "model_factory",
                        lambda provider: ScriptedChat(script=s.for_provider(provider), provider=provider))
    return s


@pytest.fixture
def client(script):
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c
