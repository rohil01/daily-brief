"""Saved days: what the sources returned on one real day, replayed so every eval run sees identical inputs.

A day file (evals/days/<name>.json) holds the request, the recorded location/weather/news, and hand-written
expectations. News timestamps are stored as minutes-before-capture, so breaking signals replay the same way.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.domain.models import Location, NewsItem, WeatherReport
from app.sources import geo, news, weather

DAYS_DIR = Path(__file__).parent / "days"


def load_days(names: list[str] | None = None) -> list[dict]:
    files = sorted(DAYS_DIR.glob("*.json"))
    days = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return [d for d in days if not names or d["name"] in names]


def dump_news(items: list[NewsItem], captured_at: datetime) -> list[dict]:
    rows = []
    for n in items:
        row = n.model_dump(mode="json", exclude={"published", "id", "breaking_score", "signals"})
        row["minutes_ago"] = int((captured_at - n.published).total_seconds() // 60) if n.published else None
        rows.append(row)
    return rows


def replay(day: dict) -> None:
    """Point the three source modules at the saved data (the graph nodes call them through the module)."""
    loc = Location(**day["location"]) if day.get("location") else None
    wx = WeatherReport(**day["weather"]) if day.get("weather") else None
    now = datetime.now(UTC)
    items = [
        NewsItem(**{k: v for k, v in row.items() if k != "minutes_ago"},
                 published=None if row.get("minutes_ago") is None else now - timedelta(minutes=row["minutes_ago"]))
        for row in day.get("news", [])
    ]

    async def geocode(_name):
        return loc

    async def get_weather(_loc):
        if wx is None:
            raise RuntimeError("no weather saved for this day")
        return wx

    async def get_news(*_args):
        return [i.model_copy() for i in items]

    geo.geocode, weather.get_weather, news.get_news = geocode, get_weather, get_news
