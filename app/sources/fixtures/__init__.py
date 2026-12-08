"""Fixture data for MOCK_DATA mode and tests. News timestamps are relative to now, so breaking signals work."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from app.config import get_settings
from app.domain.models import CalendarEvent, Location, NewsItem, WeatherReport

_DIR = Path(__file__).parent


def _load(name: str):
    return json.loads((_DIR / name).read_text(encoding="utf-8"))


def enabled() -> bool:
    return get_settings().mock_data


def location() -> Location:
    return Location(name="Seattle, Washington, US", lat=47.6062, lon=-122.3321, country_code="US",
                    timezone="America/Los_Angeles")


def weather() -> WeatherReport:
    data = _load("weather.json")
    return WeatherReport(**data, local_time=datetime.now(ZoneInfo(data["timezone"])))


def news() -> list[NewsItem]:
    now = datetime.now(UTC)
    return [
        NewsItem(**{k: v for k, v in row.items() if k != "minutes_ago"},
                 published=now - timedelta(minutes=row["minutes_ago"]))
        for row in _load("news.json")
    ]


def calendar_sample() -> list[CalendarEvent]:
    return [CalendarEvent(**row) for row in _load("calendar_sample.json")]
