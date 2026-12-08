import httpx
import pytest

from app.config import get_settings
from app.domain.models import Location
from app.sources import geo, http, news, weather
from app.sources.weather import severity_flags

RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Big story - Reuters</title><link>https://news.example/1</link>
<pubDate>Tue, 08 Dec 2026 10:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
<item><title>Other story - AP</title><link>https://news.example/2</link>
<pubDate>Tue, 08 Dec 2026 09:00:00 GMT</pubDate><source url="https://apnews.com">AP</source></item>
</channel></rss>"""

FORECAST = {
    "timezone": "America/Los_Angeles",
    "current": {"temperature_2m": 6.5, "weather_code": 95, "wind_gusts_10m": 40},
    "daily": {"weather_code": [95], "temperature_2m_max": [9.0], "temperature_2m_min": [3.0],
              "precipitation_probability_max": [90], "precipitation_sum": [12.0], "wind_gusts_10m_max": [72]},
}


@pytest.fixture
def live(monkeypatch):
    """Real source code paths (MOCK_DATA off) against a mocked HTTP transport."""
    monkeypatch.setenv("MOCK_DATA", "false")
    get_settings.cache_clear()

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "geocoding" in host:
            return httpx.Response(200, json={"results": [{"name": "Seattle", "admin1": "Washington",
                                                          "country_code": "US", "latitude": 47.6,
                                                          "longitude": -122.3, "timezone": "America/Los_Angeles"}]})
        if host == "api.open-meteo.com":
            return httpx.Response(200, json=FORECAST)
        if host == "api.weather.gov":
            return httpx.Response(200, json={"features": [{"properties": {"headline": "Wind Advisory"}}]})
        if host == "news.google.com":
            return httpx.Response(200, text=RSS)
        return httpx.Response(404)

    http.set_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    yield
    http.set_client(None)
    get_settings.cache_clear()


async def test_geocode_parses_best_match(live):
    loc = await geo.geocode("Seattle-test")
    assert loc.name == "Seattle, Washington, US" and loc.country_code == "US"


async def test_weather_flags_and_us_alerts(live):
    report = await weather.get_weather(Location(name="Seattle", lat=47.61, lon=-122.33, country_code="US"))
    assert report.condition == "thunderstorm"
    assert "thunderstorm" in report.severe_flags
    assert any("gusts" in f for f in report.severe_flags)
    assert report.alerts == ["Wind Advisory"]


async def test_news_parses_rss_into_models(live):
    from app.domain.models import NewsQuery
    items = await news.get_news([NewsQuery(interest="x", q="x-test when:1d")], "US", "Seattle")
    assert items[0].title == "Big story - Reuters" and items[0].source == "Reuters"
    assert items[0].published is not None
    assert any(i.in_top_stories for i in items)


def test_severity_thresholds():
    assert severity_flags(0, 20, 10, 20, 0) == []
    assert "extreme heat 38°C" in severity_flags(0, 38, 25, 10, 0)
    assert "freezing rain" in severity_flags(67, 1, -2, 10, 5)
