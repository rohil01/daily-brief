"""Record a live day for replay: runs the real sources + graph once and saves what the sources returned.

    uv run python -m evals.capture pune-quiet --location Pune --interests cricket "AI startups"
    uv run python -m evals.capture austin-packed --location Austin --interests "mortgage rates" --sample-calendar

Then edit evals/days/<name>.json: fill in "expect" and "questions" by hand (the printout helps).
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime

from langgraph.checkpoint.memory import MemorySaver

from app.domain.models import BriefInput, BriefState
from app.graph.builder import build_graph
from app.sources import geo, news, weather
from app.sources.calendar import sample_day
from evals.days import DAYS_DIR, dump_news


async def capture(name: str, request: dict) -> None:
    recorded: dict = {}

    def record(key, fn):
        async def wrapper(*args, **kwargs):
            recorded[key] = await fn(*args, **kwargs)
            return recorded[key]
        return wrapper

    geo.geocode = record("location", geo.geocode)
    weather.get_weather = record("weather", weather.get_weather)
    news.get_news = record("news", news.get_news)

    result = await build_graph(MemorySaver()).ainvoke(BriefState(request=BriefInput(**request)),
                                                      {"configurable": {"thread_id": name}})
    state = BriefState.model_validate(result)
    captured_at = datetime.now(UTC)
    day = {
        "name": name,
        "captured_at": captured_at.isoformat(timespec="seconds"),
        "request": request,
        "location": recorded["location"].model_dump(mode="json") if recorded.get("location") else None,
        "weather": recorded["weather"].model_dump(mode="json") if recorded.get("weather") else None,
        "news": dump_news(recorded.get("news", []), captured_at),
        "expect": {"top_any": [], "must_cite": [], "critical": [], "tone_not": None},
        "questions": [],
    }
    DAYS_DIR.mkdir(exist_ok=True)
    path = DAYS_DIR / f"{name}.json"
    path.write_text(json.dumps(day, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"saved {path}\n\nItems (ids as the graph assigned them):")
    from app.graph.prompts import render_items  # local: only needed for the printout
    print(render_items(state))
    print("\nRanked:", [(r.id, r.priority) for r in state.ranked])
    print("\nBrief:\n" + (state.brief.text if state.brief else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--location", required=True)
    ap.add_argument("--interests", nargs="*", default=[])
    ap.add_argument("--sample-calendar", action="store_true")
    ap.add_argument("--tone", default="auto")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    request = {"location": args.location, "interests": args.interests, "tone": args.tone,
               "events": [e.model_dump(mode="json") for e in sample_day()] if args.sample_calendar else []}
    asyncio.run(capture(args.name, request))


if __name__ == "__main__":
    main()
