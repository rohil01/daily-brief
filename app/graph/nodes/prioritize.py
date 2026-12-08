"""prioritize: the LLM ranks every item with a priority and a reason; a rule-based fallback keeps the brief alive."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.domain.models import BriefState, RankedItem, RankedItems
from app.graph import prompts
from app.graph.nodes import timed
from app.llm.structured import call_structured
from app.logs import log

logger = logging.getLogger("graph")


def rule_based_ranking(state: BriefState) -> list[RankedItem]:
    """Deterministic ranking used when the LLM is unavailable."""
    ranked: list[RankedItem] = []
    w = state.weather
    if w:
        if w.alerts:
            ranked.append(RankedItem(id=w.id, priority="critical", reason="official weather alert"))
        elif w.severe_flags:
            ranked.append(RankedItem(id=w.id, priority="high", reason="severe weather: " + ", ".join(w.severe_flags)))
        else:
            ranked.append(RankedItem(id=w.id, priority="normal", reason="today's weather"))
    for n in state.news:
        if n.breaking_score >= 5:
            ranked.append(RankedItem(id=n.id, priority="high", reason="; ".join(n.signals)))
    for e in state.events:
        ranked.append(RankedItem(id=e.id, priority="high" if e.priority == "high" else "normal",
                                 reason=f"scheduled at {e.start}"))
    for n in state.news:
        if n.breaking_score < 5:
            ranked.append(RankedItem(id=n.id, priority="normal" if n.breaking_score >= 2 else "low",
                                     reason=f"{n.topic} news"))
    order = {"critical": 0, "high": 1, "normal": 2, "low": 3}
    return sorted(ranked, key=lambda r: order[r.priority])


def valid_ids(state: BriefState) -> set[str]:
    ids = {n.id for n in state.news} | {e.id for e in state.events}
    if state.weather:
        ids.add(state.weather.id)
    return ids


@timed
async def prioritize(state: BriefState) -> dict:
    if not valid_ids(state):
        return {"ranked": []}
    try:
        result = await call_structured(RankedItems, [
            SystemMessage(prompts.PRIORITIZE),
            HumanMessage(f"{prompts.render_context(state)}\n\nItems:\n{prompts.render_items(state)}"),
        ], state.request.provider)
        known, seen, ranked = valid_ids(state), set(), []
        for item in result.items:  # drop invented or duplicate ids
            if item.id in known and item.id not in seen:
                seen.add(item.id)
                ranked.append(item)
        order = {"critical": 0, "high": 1, "normal": 2, "low": 3}
        ranked.sort(key=lambda r: order[r.priority])  # stable: keeps the LLM's order within a level
        return {"ranked": ranked or rule_based_ranking(state)}
    except Exception as exc:
        log(logger, "prioritize fell back to rules", logging.WARNING, error=type(exc).__name__)
        return {"ranked": rule_based_ranking(state)}
