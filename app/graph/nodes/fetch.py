"""fetch_weather / fetch_news / fetch_calendar. Each isolates its own failure into state.errors."""

from app.domain.models import BriefState, SourceError
from app.graph.nodes import timed
from app.guardrails import run
from app.sources import breaking, news, weather
from app.sources.calendar import prepare_events

MAX_NEWS_ITEMS = 12


@timed
async def fetch_weather(state: BriefState) -> dict:
    if not state.location:
        return {}
    try:
        return {"weather": await weather.get_weather(state.location)}
    except Exception as exc:
        return {"errors": [SourceError(source="weather", message=f"unavailable ({type(exc).__name__})")]}


@timed
async def fetch_news(state: BriefState) -> dict:
    loc = state.location
    city = loc.name.split(",")[0] if loc else None
    try:
        items = await news.get_news(state.queries, loc.country_code if loc else None, city)
    except Exception as exc:
        return {"errors": [SourceError(source="news", message=f"unavailable ({type(exc).__name__})")]}

    # Untrusted text: run the source guardrails on every title before it can reach a prompt.
    kept, report = [], []
    for item in items:
        title, rep = run("source", item.title, raise_on_block=False)
        report.extend(rep)
        if not any(r["action"] == "block" for r in rep):
            kept.append(item.model_copy(update={"title": title}))

    ranked = breaking.rank(kept)[:MAX_NEWS_ITEMS]
    ranked = [n.model_copy(update={"id": f"n{i}"}) for i, n in enumerate(ranked, 1)]
    return {"news": ranked, "guard_report": report}


@timed
async def fetch_calendar(state: BriefState) -> dict:
    return {"events": prepare_events(state.request.events)}
