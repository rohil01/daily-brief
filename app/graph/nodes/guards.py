"""input_guard (before any fetch) and output_guard (after write_brief, can trigger one rewrite).

output_guard runs the plug-in output guardrails (text only) plus two checks that need the graph state,
so they live here rather than in app/guardrails: the brief must open with a top-ranked item, and every
number in a cited sentence must appear in the items it cites.
"""

import re

from app.domain.models import BriefState
from app.graph import prompts
from app.graph.nodes import timed
from app.graph.nodes.write import CITATION
from app.guardrails import run

MAX_ATTEMPTS = 2
LEAD_TOP_N = 3
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
# Skips labels glued to letters (Q4, H1, 5G) but keeps ordinals (3rd) and units after a space (68 km/h).
NUMBER = re.compile(r"(?<![A-Za-z\d])\d[\d,]*(?:[.:]\d+)?(?!(?!(?:st|nd|rd|th)\b)[A-Za-z])")


def _norm(num: str) -> str:
    """09:30 == 9:30, 1,500 == 1500, 6.0 == 6."""
    parts = re.split(r"([.:])", num.replace(",", ""))
    parts = [p.lstrip("0") or "0" if p not in ".:" else p for p in parts]
    out = "".join(parts)
    return out[:-2] if out.endswith(".0") else out


def numbers_in(text: str) -> set[str]:
    return {_norm(n) for n in NUMBER.findall(CITATION.sub("", text))}


def as_written(sentence: str, normalised: set[str]) -> str:
    """The numbers as the brief wrote them ("17:00", not "17:0"), for a readable rewrite reason."""
    raw = [n for n in NUMBER.findall(CITATION.sub("", sentence)) if _norm(n) in normalised]
    return ", ".join(dict.fromkeys(raw))


def with_12h(nums: set[str]) -> set[str]:
    """Items use 24-hour times; a brief may say "6:10 PM" for 18:10."""
    extra = set()
    for n in nums:
        h, sep, m = n.partition(":")
        if sep and h.isdigit() and int(h) != 12:
            extra.add(f"{int(h) % 12 or 12}:{m}")
    return nums | extra


def lead_problem(state: BriefState) -> str | None:
    """The first cited item must be one of the top-ranked items. Opening with the weather is also fine,
    unless something is critical."""
    first = CITATION.search(state.brief.text)
    top = [r.id for r in state.ranked[:LEAD_TOP_N]]
    allowed = set(top)
    if state.weather and not any(r.priority == "critical" for r in state.ranked):
        allowed.add(state.weather.id)
    if not first or not top or first.group(1) in allowed:
        return None
    return f"the brief opens with [{first.group(1)}], but it must open with a top-ranked item ({', '.join(top)})"


def number_problems(state: BriefState) -> list[str]:
    """Every number in a sentence must appear in an item that sentence cites (or the date/time context).

    A sentence with numbers and no citation fails too; otherwise dropping the citation would pass the check.
    """
    items = {m.group(1): line for line in prompts.render_items(state).splitlines()
             if (m := re.match(r"\[([a-z]\d+)\]", line))}
    context = numbers_in(prompts.render_context(state))
    problems = []
    for sentence in SENTENCE.split(state.brief.text):
        cited = [i for i in CITATION.findall(sentence) if i in items]
        if not cited:
            if uncited := numbers_in(sentence) - with_12h(context):
                problems.append(f'"{sentence.strip()[:90]}": {as_written(sentence, uncited)} has no citation')
            continue
        allowed = with_12h(context.union(*(numbers_in(items[i]) for i in cited)))
        if missing := numbers_in(sentence) - allowed:
            ids = ", ".join(f"[{i}]" for i in cited)
            problems.append(f'"{CITATION.sub("", sentence).strip()[:90]}": {as_written(sentence, missing)} '
                            f"not found in {ids}")
    return problems


@timed
async def input_guard(state: BriefState) -> dict:
    """Every user-typed string goes through the input stage. A block raises GuardrailBlocked (-> HTTP 422)."""
    req = state.request
    report: list[dict] = []

    def check(text: str | None) -> str | None:
        if text is None:
            return None
        cleaned, rep = run("input", text)
        report.extend(rep)
        return cleaned

    events = [e.model_copy(update={"title": check(e.title), "location": check(e.location)})
              for e in req.events]
    clean = req.model_copy(update={
        "location": check(req.location),
        "interests": [check(i) for i in req.interests],
        "events": events,
    })
    return {"request": clean, "guard_report": report}


@timed
async def output_guard(state: BriefState) -> dict:
    text, report = run("output", state.brief.text, raise_on_block=False)
    if lead := lead_problem(state):
        report.append({"guard": "lead_order", "stage": "output", "action": "block", "reason": lead})
    if nums := number_problems(state):
        reason = "cite the item that holds each number: " + "; ".join(nums)
        report.append({"guard": "cited_numbers", "stage": "output", "action": "block", "reason": reason})
    blocked = next((r for r in report if r["action"] == "block"), None)
    if blocked and state.attempts < MAX_ATTEMPTS:
        return {"rewrite_reason": blocked["reason"], "guard_report": report}
    if blocked:
        report.append({"guard": blocked["guard"], "stage": "output", "action": "warn",
                       "reason": "still failing after rewrite; returned as-is"})
    return {"brief": state.brief.model_copy(update={"text": text}), "rewrite_reason": None,
            "guard_report": report}


def after_output_guard(state: BriefState) -> str:
    return "write_brief" if state.rewrite_reason else "__end__"
