"""Typed domain models, LLM output schemas and the LangGraph state."""

import operator
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

Priority = Literal["critical", "high", "normal", "low"]


# --- Inputs -------------------------------------------------------------------
class CalendarEvent(BaseModel):
    id: str = ""
    title: str = Field(min_length=1, max_length=120)
    start: str = Field(pattern=r"^\d{2}:\d{2}$", description="HH:MM, user's local time")
    end: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    location: str | None = Field(default=None, max_length=120)
    priority: Literal["high", "normal"] = "normal"


class BriefInput(BaseModel):
    location: str | None = Field(default=None, max_length=100)
    lat: float | None = Field(default=None, ge=-90, le=90)
    lon: float | None = Field(default=None, ge=-180, le=180)
    interests: list[str] = Field(default_factory=list, max_length=10)
    events: list[CalendarEvent] = Field(default_factory=list, max_length=20)
    tone: str = "auto"
    provider: str | None = None

    @field_validator("interests")
    @classmethod
    def _clean_interests(cls, v: list[str]) -> list[str]:
        return [i.strip()[:80] for i in v if i.strip()]


# --- Sources ------------------------------------------------------------------
class Location(BaseModel):
    name: str
    lat: float
    lon: float
    country_code: str | None = None
    timezone: str | None = None


class WeatherReport(BaseModel):
    id: str = "w1"
    location: str
    timezone: str
    local_time: datetime
    condition: str
    temp_c: float
    high_c: float
    low_c: float
    precip_prob_pct: int
    wind_gust_kmh: float
    severe_flags: list[str] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list, description="Official alerts (NWS, US only)")


class NewsQuery(BaseModel):
    interest: str = Field(description="The user interest this query serves")
    q: str = Field(description="Google News search query, may use quotes, OR, -term, when:1d")


class NewsItem(BaseModel):
    id: str = ""
    title: str
    url: str
    source: str = ""
    published: datetime | None = None
    topic: str = ""
    outlets: int = 1
    in_top_stories: bool = False
    breaking_score: float = 0.0
    signals: list[str] = Field(default_factory=list)


class SourceError(BaseModel):
    source: str
    message: str


# --- LLM structured outputs ---------------------------------------------------
class QueryPlan(BaseModel):
    queries: list[NewsQuery] = Field(description="1-2 queries per interest")


class RankedItem(BaseModel):
    id: str = Field(description="Item id, e.g. w1, n3, c2")
    priority: Priority
    reason: str = Field(description="One short line explaining the priority")


class RankedItems(BaseModel):
    items: list[RankedItem] = Field(description="All relevant items, most important first")


class ToneChoice(BaseModel):
    skill: str
    reason: str


class Brief(BaseModel):
    text: str = Field(description="The brief, with [id] citation tags after each claim")
    cited_ids: list[str] = Field(default_factory=list, description="Every id cited in the text")


class Answer(BaseModel):
    # First on purpose: structured output fills fields in order, so the model decides scope before answering.
    out_of_scope: bool = Field(
        default=False, description="True if the question is unsafe or not about the user's news, weather or calendar"
    )
    text: str = Field(description="Short answer with [id] citation tags")
    cited_ids: list[str] = Field(default_factory=list)


# --- Graph state --------------------------------------------------------------
def merge_dicts(a: dict, b: dict) -> dict:
    return {**a, **b}


class BriefState(BaseModel):
    request: BriefInput
    location: Location | None = None
    weather: WeatherReport | None = None
    queries: list[NewsQuery] = Field(default_factory=list)
    news: list[NewsItem] = Field(default_factory=list)
    events: list[CalendarEvent] = Field(default_factory=list)
    ranked: list[RankedItem] = Field(default_factory=list)
    tone: ToneChoice | None = None
    brief: Brief | None = None
    rewrite_reason: str | None = None
    attempts: int = 0
    # Written by parallel branches -> reducers merge instead of overwrite.
    errors: Annotated[list[SourceError], operator.add] = Field(default_factory=list)
    guard_report: Annotated[list[dict], operator.add] = Field(default_factory=list)
    node_ms: Annotated[dict[str, int], merge_dicts] = Field(default_factory=dict)
