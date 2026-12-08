"""route_tone: the orchestrator picks a tone skill (user choice, or LLM on 'auto'), then a safety override."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.domain.models import BriefState, ToneChoice
from app.graph import prompts
from app.graph.nodes import timed
from app.llm.structured import call_structured
from app.logs import log
from app.skills.loader import load_skills

logger = logging.getLogger("graph")
DEFAULT_SKILL = "professional"


def tone_context(state: BriefState) -> str:
    critical = [r.id for r in state.ranked if r.priority == "critical"]
    local = state.weather.local_time if state.weather else None
    return (
        (f"Local time: {local:%A %H:%M}. " if local else "")
        + f"Calendar events today: {len(state.events)}. "
        + f"High-priority events: {sum(e.priority == 'high' for e in state.events)}. "
        + f"Critical items: {len(critical)}. "
        + "Top items: " + "; ".join(f"{r.priority} {r.reason}" for r in state.ranked[:3])
    )


def safety_override(choice: ToneChoice, state: BriefState) -> ToneChoice:
    """Deterministic: never a casual tone when something critical is happening."""
    if choice.skill == "casual" and any(r.priority == "critical" for r in state.ranked):
        return ToneChoice(skill=DEFAULT_SKILL,
                          reason=f"switched from casual: a critical item is present ({choice.reason})")
    return choice


@timed
async def route_tone(state: BriefState) -> dict:
    skills = load_skills()
    requested = state.request.tone
    if requested in skills:
        choice = ToneChoice(skill=requested, reason="chosen by user")
    else:
        listing = "\n".join(f"- {s.meta.name}: {s.meta.description} Use when: {s.meta.when_to_use}"
                            for s in skills.values())
        try:
            choice = await call_structured(ToneChoice, [
                SystemMessage(prompts.ROUTE_TONE.format(skills=listing)),
                HumanMessage(tone_context(state)),
            ], state.request.provider)
            if choice.skill not in skills:
                choice = ToneChoice(skill=DEFAULT_SKILL, reason=f"router picked unknown skill '{choice.skill}'")
        except Exception as exc:
            log(logger, "route_tone fell back to default", logging.WARNING, error=type(exc).__name__)
            choice = ToneChoice(skill=DEFAULT_SKILL, reason="router unavailable, default tone")
    return {"tone": safety_override(choice, state)}
