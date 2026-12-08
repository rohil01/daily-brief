"""output_guard's state-aware checks: the brief opens with a top-ranked item, and numbers match their citations."""

from datetime import UTC, datetime

from app.domain.models import Brief, BriefInput, BriefState, CalendarEvent, RankedItem, WeatherReport
from app.graph.nodes.guards import lead_problem, number_problems, numbers_in

WX = WeatherReport(location="Seattle", timezone="UTC", local_time=datetime(2026, 12, 8, 7, 0, tzinfo=UTC),
                   condition="rain", temp_c=6.5, high_c=9, low_c=3, precip_prob_pct=85, wind_gust_kmh=68)
EVENT = CalendarEvent(id="c1", title="Team standup", start="09:30", end="09:45")


def _state(text: str, ranked=("w1", "c1", "n1", "n2")) -> BriefState:
    return BriefState(request=BriefInput(location="Seattle"), weather=WX, events=[EVENT],
                      ranked=[RankedItem(id=i, priority="normal", reason="") for i in ranked],
                      brief=Brief(text=text))


def test_numbers_are_normalised_and_citation_ids_ignored():
    assert numbers_in("Standup at 09:30 [c1], ₹1,500 crore, 6.0 km [n12]") == {"9:30", "1500", "6"}
    assert numbers_in("Q4 volume, H1 results, 5G rollout, 3rd quarter") == {"3"}


def test_numbers_must_come_from_the_cited_item():
    ok = _state("Gusts reach 68 km/h with an 85% chance of rain [w1]. Standup is at 9:30 [c1].")
    assert number_problems(ok) == []
    wrong = _state("Gusts reach 68 km/h [c1]. Standup is at 10:15 [c1].")
    assert number_problems(wrong) == ['"Gusts reach 68 km/h .": 68 not found in [c1]',
                                      '"Standup is at 10:15 .": 10:15 not found in [c1]']


def test_date_context_is_allowed_but_uncited_numbers_are_not():
    assert number_problems(_state("Tuesday 8 December, 07:00: rain at 85% [w1]. Good morning.")) == []
    # dropping the citation must not be a way to pass the check
    assert number_problems(_state("Rain at 85% [w1]. Leave by 17:00.")) == ['"Leave by 17:00.": 17:00 has no citation']


def test_brief_must_open_with_a_top_ranked_item():
    assert lead_problem(_state("Rain all day [w1]. Then standup [c1].")) is None
    problem = lead_problem(_state("A minor story first [n2]. Rain [w1]."))
    assert problem and "[n2]" in problem and "w1, c1, n1" in problem


async def test_wrong_number_triggers_one_rewrite(script):
    from tests.test_graph import run

    script.responses["text"] = "x " * 150 + "Gusts reach 99 km/h [w1]."
    state = await run(BriefInput(location="Seattle"))
    assert state.attempts == 2
    assert [r["action"] for r in state.guard_report if r["guard"] == "cited_numbers"] == ["block", "block", "warn"]


def test_12_hour_times_match_24_hour_items():
    late = CalendarEvent(id="c2", title="Flight", start="18:10")
    state = _state("Your flight leaves at 6:10 PM [c2].").model_copy(update={"events": [EVENT, late]})
    assert number_problems(state) == []


def test_weather_may_open_unless_something_is_critical():
    quiet = _state("Rain all day [w1]. A story [n2].", ranked=("n1", "n2", "c1", "w1"))
    assert lead_problem(quiet) is None
    critical = quiet.model_copy(update={"ranked": [RankedItem(id="n1", priority="critical", reason=""),
                                                   *quiet.ranked[1:]]})
    assert lead_problem(critical)
