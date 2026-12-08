"""The eval scoring itself (no LLM): grounding maths, expectation checks, replay, baseline comparison."""

from app.domain.models import Brief, BriefInput, BriefState, RankedItem, ToneChoice
from evals.days import load_days, replay
from evals.run import compare
from evals.scoring import ClaimCheck, Judgement, checks, grounding_score

WORDS = " ".join(["word"] * 150)


def _state(ranked, cited, skill="professional"):
    return BriefState(request=BriefInput(location="X"),
                      ranked=[RankedItem(id=i, priority=p, reason="") for i, p in ranked],
                      tone=ToneChoice(skill=skill, reason=""), brief=Brief(text=WORDS, cited_ids=cited))


def test_grounding_counts_partial_as_half_and_ignores_uncited():
    j = Judgement(priority_ok=True, claims=[
        ClaimCheck(claim="a", verdict="supported"), ClaimCheck(claim="b", verdict="partial"),
        ClaimCheck(claim="c", verdict="unsupported"), ClaimCheck(claim="d", verdict="uncited"),
    ])
    assert grounding_score(j) == 0.5
    assert grounding_score(Judgement(priority_ok=True, claims=[])) is None


def test_checks_follow_only_the_rules_a_day_defines():
    state = _state([("w1", "critical"), ("n1", "high")], ["w1"], skill="casual")
    out = checks(state, {"top_any": ["w1"], "must_cite": ["w1", "c4"], "tone_not": "casual",
                         "critical": ["w1"], "no_critical": True})
    assert out == {"length": True, "leads_with_top_item": True, "top_priority": True,
                   "cites_key_items": False, "tone": False,
                   "flags_critical": True, "no_false_critical": False}
    assert checks(state, {}) == {"length": True, "leads_with_top_item": True}


def test_compare_flags_only_drops_beyond_tolerance():
    base = {"grounding_mean": 0.9, "check_pass_rate": 0.9}
    assert compare({"grounding_mean": 0.87, "check_pass_rate": 0.85}, base) == []
    assert len(compare({"grounding_mean": 0.80, "check_pass_rate": 0.70}, base)) == 2


async def test_saved_days_replay_into_the_sources(monkeypatch):
    from app.sources import geo, news, weather

    for mod, fn in ((geo, "geocode"), (weather, "get_weather"), (news, "get_news")):
        monkeypatch.setattr(mod, fn, getattr(mod, fn))  # restored after the test, since replay() patches globally
    day = load_days(["seattle-breaking"])[0]
    replay(day)
    assert (await geo.geocode("anything")).name.startswith("Seattle")
    assert (await weather.get_weather(None)).alerts
    items = await news.get_news([], "US", "Seattle")
    assert len(items) == len(day["news"]) and items[0].published is not None
