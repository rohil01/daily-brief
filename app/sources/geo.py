"""Location lookup: Open-Meteo forward geocoding, OpenStreetMap Nominatim reverse geocoding."""

import asyncio
import time

from app.cache import ttl_cache
from app.domain.models import Location
from app.retry import transient_retry
from app.sources import fixtures, http

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"

_nominatim_lock = asyncio.Lock()
_nominatim_last = 0.0


@ttl_cache(lambda: 86400)
@transient_retry
async def geocode(name: str) -> Location | None:
    """Best match for a typed place name, or None."""
    if fixtures.enabled():
        return fixtures.location()
    data = (await http.get(GEOCODE_URL, name=name, count=1, language="en", format="json")).json()
    results = data.get("results") or []
    if not results:
        return None
    r = results[0]
    label = ", ".join(p for p in (r.get("name"), r.get("admin1"), r.get("country_code")) if p)
    return Location(name=label, lat=r["latitude"], lon=r["longitude"],
                    country_code=r.get("country_code"), timezone=r.get("timezone"))


@ttl_cache(lambda: 86400)
@transient_retry
async def reverse_geocode(lat: float, lon: float) -> Location:
    """Display name for browser coordinates. Nominatim policy: max 1 request/second."""
    if fixtures.enabled():
        return fixtures.location().model_copy(update={"lat": lat, "lon": lon})
    global _nominatim_last
    async with _nominatim_lock:
        wait = 1.0 - (time.monotonic() - _nominatim_last)
        if wait > 0:
            await asyncio.sleep(wait)
        _nominatim_last = time.monotonic()
        data = (await http.get(REVERSE_URL, lat=lat, lon=lon, format="jsonv2", zoom=10)).json()
    addr = data.get("address", {})
    city = addr.get("city") or addr.get("town") or addr.get("village") or addr.get("county") or "Your location"
    cc = (addr.get("country_code") or "").upper() or None
    label = ", ".join(p for p in (city, addr.get("state"), cc) if p)
    return Location(name=label, lat=lat, lon=lon, country_code=cc)
