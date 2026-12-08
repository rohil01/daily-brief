"""Pluggable guardrails.

A guardrail is one function `(text: str) -> GuardResult`, registered for one or more stages
with @guardrail(...). Guards never import each other; the runner chains them.

Stages:
  input          user-provided text (location, interests, events, questions)
  source         untrusted fetched text (news titles) before it reaches a prompt
  output         the full brief / answer
  output_stream  one sentence at a time while streaming
  answer         a Q&A answer (short, so length guards don't apply)
"""

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from app.config import get_settings

Stage = Literal["input", "source", "output", "output_stream", "answer"]
STAGES: tuple[Stage, ...] = ("input", "source", "output", "output_stream", "answer")


class GuardResult(BaseModel):
    action: Literal["pass", "fix", "block"]
    text: str
    reason: str = ""

    @classmethod
    def ok(cls, text: str) -> "GuardResult":
        return cls(action="pass", text=text)


REGISTRY: dict[str, list[tuple[str, Callable]]] = {s: [] for s in STAGES}


class GuardrailBlocked(Exception):
    def __init__(self, guard: str, reason: str, report: list[dict]):
        super().__init__(f"{guard}: {reason}")
        self.guard, self.reason, self.report = guard, reason, report


def guardrail(*stages: Stage):
    """Register a guard for the given stages. The guard may accept `(text)` or `(text, stage)`."""

    def deco(fn: Callable) -> Callable:
        for stage in stages:
            if stage not in REGISTRY:
                raise ValueError(f"unknown guardrail stage {stage!r}")
            if fn.__name__ not in {name for name, _ in REGISTRY[stage]}:
                REGISTRY[stage].append((fn.__name__, fn))
        return fn

    return deco


def _call(fn: Callable, text: str, stage: Stage) -> GuardResult:
    return fn(text, stage) if fn.__code__.co_argcount >= 2 else fn(text)


def run(stage: Stage, text: str, raise_on_block: bool = True) -> tuple[str, list[dict]]:
    """Run every enabled guard for `stage` in order.

    "fix" passes its cleaned text to the next guard; "block" stops the chain and raises
    GuardrailBlocked (or returns, with the block in the report, when raise_on_block=False).
    Returns (final_text, report).
    """
    disabled = get_settings().disabled_guards
    report: list[dict] = []
    for name, fn in REGISTRY[stage]:
        if name in disabled:
            continue
        result = _call(fn, text, stage)
        if result.action != "pass":
            report.append({"guard": name, "stage": stage, "action": result.action, "reason": result.reason})
        if result.action == "block":
            if raise_on_block:
                raise GuardrailBlocked(name, result.reason, report)
            return text, report
        text = result.text
    return text, report


def names(stage: Stage) -> list[str]:
    return [n for n, _ in REGISTRY[stage]]
