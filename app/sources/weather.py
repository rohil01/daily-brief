"""Weather: Open-Meteo forecast + severity thresholds, plus official NWS alerts for US locations."""

from datetime import datetime
from zoneinfo import ZoneInfo

from app.cache import ttl_cache
from app.config import get_settings
from app.domain.models import Location, WeatherReport
from app.retry import transient_retry
from app.sources import fixtures, http

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
NWS_ALERTS_URL = "https://api.weather.gov/alerts/active"

WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "rime fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
    81: "heavy rain showers", 82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


def severity_flags(code: int, high_c: float, low_c: float, gust_kmh: float, precip_mm: float) -> list[str]:
    """Deterministic severe-weather flags (Open-Meteo has no alerts)."""
    flags = []
    if code >= 95:
        flags.append("thunderstorm")
    if code in (66, 67, 56, 57):
        flags.append("freezing rain")
    if code in (75, 86):
        flags.append("heavy snow")
    if gust_kmh > 60:
        flags.append(f"strong wind gusts {gust_kmh:.0f} km/h")
    if high_c >= 35:
        flags.append(f"extreme heat {high_c:.0f}°C")
    if low_c <= -10:
        flags.append(f"extreme cold {low_c:.0f}°C")
    if precip_mm >= 30:
        flags.append(f"heavy precipitation {precip_mm:.0f} mm")
    return flags


@transient_retry
async def _nws_alerts(lat: float, lon: float) -> list[str]:
    data = (await http.get(NWS_ALERTS_URL, point=f"{lat:.4f},{lon:.4f}")).json()
    return [f["properties"]["headline"] for f in data.get("features", []) if f["properties"].get("headline")]


@ttl_cache(lambda: get_settings().weather_cache_ttl_s)
@transient_retry
async def _forecast(lat: float, lon: float) -> dict:
    return (await http.get(
        FORECAST_URL, latitude=lat, longitude=lon, timezone="auto", forecast_days=1,
        current="temperature_2m,weather_code,wind_gusts_10m",
        daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
              "precipitation_sum,wind_gusts_10m_max",
    )).json()


async def get_weather(loc: Location) -> WeatherReport:
    if fixtures.enabled():
        return fixtures.weather()
    data = await _forecast(round(loc.lat, 3), round(loc.lon, 3))
    cur, day = data["current"], data["daily"]
    tz = data.get("timezone", "UTC")
    code = int(day["weather_code"][0])
    high, low = float(day["temperature_2m_max"][0]), float(day["temperature_2m_min"][0])
    gust = float(day["wind_gusts_10m_max"][0] or 0)
    alerts: list[str] = []
    if (loc.country_code or "").upper() == "US":
        try:
            alerts = await _nws_alerts(loc.lat, loc.lon)
        except Exception:  # alerts are a bonus; never fail the weather because of them
            alerts = []
    return WeatherReport(
        location=loc.name,
        timezone=tz,
        local_time=datetime.now(ZoneInfo(tz)),
        condition=WMO.get(int(cur["weather_code"]), "unknown"),
        temp_c=float(cur["temperature_2m"]),
        high_c=high,
        low_c=low,
        precip_prob_pct=int(day["precipitation_probability_max"][0] or 0),
        wind_gust_kmh=gust,
        severe_flags=severity_flags(code, high, low, gust, float(day["precipitation_sum"][0] or 0)),
        alerts=alerts,
    )
