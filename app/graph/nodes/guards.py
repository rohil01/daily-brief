"""input_guard (before any fetch) and output_guard (after write_brief, can trigger one rewrite)."""

from app.domain.models import BriefState
from app.graph.nodes import timed
from app.guardrails import run

MAX_ATTEMPTS = 2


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
