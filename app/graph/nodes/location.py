from app.domain.models import BriefState, SourceError
from app.graph.nodes import timed
from app.sources import geo


@timed
async def resolve_location(state: BriefState) -> dict:
    """Browser coordinates win over typed text. Failure is recorded; the brief continues without weather."""
    req = state.request
    try:
        if req.lat is not None and req.lon is not None:
            return {"location": await geo.reverse_geocode(req.lat, req.lon)}
        if req.location:
            loc = await geo.geocode(req.location)
            if loc:
                return {"location": loc}
            return {"errors": [SourceError(source="location", message=f"no match for '{req.location}'")]}
        return {"errors": [SourceError(source="location", message="no location given")]}
    except Exception as exc:
        return {"errors": [SourceError(source="location", message=f"lookup failed ({type(exc).__name__})")]}
