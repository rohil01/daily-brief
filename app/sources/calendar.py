"""Simulated calendar: the user's typed events (or the sample day), assigned ids and sorted."""

from app.domain.models import CalendarEvent
from app.sources import fixtures


def sample_day() -> list[CalendarEvent]:
    return fixtures.calendar_sample()


def prepare_events(events: list[CalendarEvent]) -> list[CalendarEvent]:
    """Events are today's by definition (HH:MM local time); sort by start and assign citation ids."""
    ordered = sorted(events, key=lambda e: e.start)
    return [e.model_copy(update={"id": f"c{i}"}) for i, e in enumerate(ordered, 1)]
