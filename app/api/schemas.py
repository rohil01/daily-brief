"""API request/response models. Field limits are the first input check, before guardrails."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.domain.models import BriefInput, CalendarEvent, RankedItem, SourceError, ToneChoice


class BriefRequest(BriefInput):
    @model_validator(mode="after")
    def _needs_location_or_interests(self) -> "BriefRequest":
        if (self.lat is None) != (self.lon is None):
            raise ValueError("lat and lon must be given together")
        if not (self.location or self.lat is not None or self.interests or self.events):
            raise ValueError("give at least a location, interests or calendar events")
        return self


class AskRequest(BaseModel):
    thread_id: str = Field(min_length=8, max_length=64)
    question: str = Field(min_length=2, max_length=500)
    provider: str | None = None


class SourceRef(BaseModel):
    kind: Literal["weather", "news", "event"]
    label: str
    detail: str = ""
    url: str | None = None


class ModelUsage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    est_cost_usd: float | None


class Usage(BaseModel):
    requested_provider: str
    primary_model: str
    fallback_used: bool
    models: list[ModelUsage]
    total_est_cost_usd: float | None
    node_ms: dict[str, int] = Field(default_factory=dict)
    tool_retries: dict[str, int] = Field(default_factory=dict)
    tone_reason: str | None = None


class BriefResponse(BaseModel):
    thread_id: str
    location: str | None
    brief: str
    cited_ids: list[str]
    sources: dict[str, SourceRef]
    ranked: list[RankedItem]
    tone: ToneChoice | None
    errors: list[SourceError]
    guard_report: list[dict]
    usage: Usage


class AskResponse(BaseModel):
    answer: str
    cited_ids: list[str]
    sources: dict[str, SourceRef]
    guard_report: list[dict]
    usage: Usage


class ProvidersResponse(BaseModel):
    providers: list[str]
    default: str
    skills: list[dict]
    sample_events: list[CalendarEvent]
