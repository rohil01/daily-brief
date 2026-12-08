from langgraph.checkpoint.memory import InMemorySaver

from app.domain.models import BriefInput, BriefState, CalendarEvent
from app.graph.builder import build_graph
from app.graph.nodes.queries import _plan, plan_queries
from app.sources import weather

EVENTS = [CalendarEvent(title="Flight to Denver", start="18:10", priority="high"),
          CalendarEvent(title="Team standup", start="09:30")]


async def run(req: BriefInput) -> BriefState:
    graph = build_graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-graph"}}
    await graph.ainvoke(BriefState(request=req), cfg)
    return BriefState.model_validate((await graph.aget_state(cfg)).values)


async def test_end_to_end_brief(script):
    state = await run(BriefInput(location="Seattle", interests=["AI startups"], events=EVENTS))
    assert state.weather and state.news and [e.id for e in state.events] == ["c1", "c2"]
    assert state.events[0].title == "Team standup"  # sorted by start time
    assert "zz9" not in {r.id for r in state.ranked}  # invented id dropped
    assert state.ranked[0].priority == "critical"
    assert state.tone.skill == "professional"  # casual overridden: critical item present
    assert state.brief.cited_ids and set(state.brief.cited_ids) <= {"w1", "c1", "c2", "c3", "c4"} | {
        n.id for n in state.news}
    assert set(state.node_ms) >= {"fetch_weather", "fetch_news", "prioritize", "write_brief"}


async def test_failing_source_still_yields_brief(script, monkeypatch):
    async def boom(_loc):
        raise RuntimeError("weather down")

    monkeypatch.setattr(weather, "get_weather", boom)
    state = await run(BriefInput(location="Seattle", interests=["AI startups"]))
    assert state.weather is None
    assert any(e.source == "weather" for e in state.errors)
    assert state.brief.text


async def test_short_brief_is_rewritten_once_then_warned(script):
    script.responses["text"] = "Too short [w1]."
    state = await run(BriefInput(location="Seattle"))
    assert state.attempts == 2
    assert [r["action"] for r in state.guard_report if r["guard"] == "word_count"] == ["block", "block", "warn"]


async def test_llm_down_uses_rule_based_ranking_and_fallback_queries(script):
    _plan.cache_clear()
    script.responses["RankedItems"] = RuntimeError("bad key")
    script.responses["QueryPlan"] = RuntimeError("bad key")
    state = await run(BriefInput(location="Seattle", interests=["Seahawks"]))
    assert state.ranked[0].id == "w1" and state.ranked[0].priority == "critical"  # official alert

    update = await plan_queries.__wrapped__(BriefState(request=BriefInput(interests=["Seahawks"])))
    assert update["queries"][0].q == "Seahawks when:1d"


async def test_malformed_structured_output_is_reasked(script):
    from pydantic import ValidationError

    from app.domain.models import ToneChoice
    from app.llm.structured import call_structured

    try:
        ToneChoice.model_validate({})
    except ValidationError as err:
        invalid = err
    script.failures["anthropic"] = [invalid]
    script.failures["openai"] = [invalid]
    result = await call_structured(ToneChoice, [], None)
    assert result.skill == "casual"
    assert [p for p, _ in script.calls] == ["anthropic", "openai", "anthropic"]  # both invalid -> re-ask
