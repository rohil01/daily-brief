"""Scoring: deterministic checks against a day's expectations, plus an LLM judge for grounding and priority."""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.domain.models import BriefState
from app.graph import prompts
from app.graph.nodes.guards import lead_problem
from app.guardrails.word_count import MAX_WORDS, MIN_WORDS, count_words
from app.llm.structured import call_structured


class ClaimCheck(BaseModel):
    claim: str
    cited_ids: list[str] = Field(default_factory=list)
    verdict: Literal["supported", "partial", "unsupported", "uncited"]
    note: str = ""


class Judgement(BaseModel):
    claims: list[ClaimCheck]
    priority_ok: bool = Field(description="True if the brief leads with the most urgent/important items")
    priority_note: str = ""


JUDGE = """You grade a personal daily brief against the data it was written from.

1. Split the brief into its factual claims (skip greetings and pure advice; advice that states a fact counts).
2. For each claim list the ids it cites and give a verdict:
   - supported: every fact in the claim (numbers, times, names, events) is stated in the cited items
   - partial: some facts are in the cited items, others are missing from them or slightly wrong
   - unsupported: the cited items do not support the claim, or contradict it
   - uncited: a factual claim with no citation
   A fact that appears in a different item than the one cited is "partial".
3. Priority: priority_ok is true if the brief opens with the most urgent items in the data (official weather
   alerts and severe weather, breaking news covered by several outlets, time-bound high-priority events) before
   routine news. Explain in priority_note.
Be strict about numbers and times."""


async def judge(state: BriefState, provider: str | None) -> Judgement:
    return await call_structured(Judgement, [
        SystemMessage(JUDGE),
        HumanMessage(f"{prompts.render_context(state)}\n\nData:\n{prompts.render_items(state)}"
                     f"\n\nBrief:\n{state.brief.text if state.brief else ''}"),
    ], provider)


def grounding_score(j: Judgement) -> float | None:
    """Share of cited claims the cited items support (partial = half). None when nothing is cited."""
    cited = [c for c in j.claims if c.verdict != "uncited"]
    if not cited:
        return None
    return sum({"supported": 1.0, "partial": 0.5}.get(c.verdict, 0.0) for c in cited) / len(cited)


def checks(state: BriefState, expect: dict) -> dict[str, bool]:
    """Pass/fail rules from the day file. Only rules the day defines are checked."""
    cited = set(state.brief.cited_ids) if state.brief else set()
    words = count_words(state.brief.text) if state.brief else 0
    out = {"length": MIN_WORDS <= words <= MAX_WORDS, "leads_with_top_item": lead_problem(state) is None}
    if top := expect.get("top_any"):
        out["top_priority"] = bool(state.ranked) and state.ranked[0].id in top
    if must := expect.get("must_cite"):
        out["cites_key_items"] = set(must) <= cited
    if bad := expect.get("tone_not"):
        out["tone"] = bool(state.tone) and state.tone.skill != bad
    if expect.get("critical"):
        out["flags_critical"] = any(r.priority == "critical" and r.id in expect["critical"] for r in state.ranked)
    if expect.get("no_critical"):  # a quiet day: nothing should be raised to critical (false alarms)
        out["no_false_critical"] = all(r.priority != "critical" for r in state.ranked)
    return out
