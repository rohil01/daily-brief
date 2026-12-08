import pytest
from pydantic import ValidationError

from app.domain.models import BriefInput, BriefState, RankedItem, ToneChoice
from app.graph.nodes.tone import route_tone, safety_override
from app.skills.loader import load_skills, parse_skill


def test_all_skill_files_load_and_validate():
    skills = load_skills()
    assert {"professional", "casual", "concise", "executive"} <= set(skills)
    assert all(s.instructions for s in skills.values())


def test_malformed_skill_fails_validation():
    with pytest.raises(ValidationError):
        parse_skill("---\nname: Bad Name\ndescription: x\nwhen_to_use: y\nmax_words: 5\n---\nbody")


def _state(priority: str, tone: str = "auto") -> BriefState:
    return BriefState(request=BriefInput(tone=tone),
                      ranked=[RankedItem(id="w1", priority=priority, reason="r")])


def test_safety_override_blocks_casual_when_critical():
    assert safety_override(ToneChoice(skill="casual", reason="x"), _state("critical")).skill == "professional"
    assert safety_override(ToneChoice(skill="casual", reason="x"), _state("normal")).skill == "casual"


async def test_user_choice_wins_over_router(script):
    update = await route_tone(_state("normal", tone="executive"))
    assert update["tone"].skill == "executive"
    assert not any(kind == "ToneChoice" for _, kind in script.calls)


async def test_auto_routes_via_llm_and_unknown_skill_falls_back(script):
    script.responses["ToneChoice"] = ToneChoice(skill="concise", reason="packed calendar")
    assert (await route_tone(_state("normal")))["tone"].skill == "concise"
    script.responses["ToneChoice"] = ToneChoice(skill="pirate", reason="arr")
    assert (await route_tone(_state("normal")))["tone"].skill == "professional"
