"""HTTP API: /healthz, /providers, /locate, /brief, /brief/stream (SSE), /ask."""

import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import contextmanager

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from langchain_core.callbacks import get_usage_metadata_callback

from app.api.schemas import (
    AskRequest,
    AskResponse,
    BriefRequest,
    BriefResponse,
    ModelUsage,
    ProvidersResponse,
    SourceRef,
    Usage,
)
from app.config import get_settings
from app.domain.models import BriefInput, BriefState, Location
from app.graph.nodes.ask import answer_question
from app.graph.nodes.prioritize import valid_ids
from app.graph.nodes.write import clean_citations
from app.guardrails import GuardrailBlocked, run
from app.llm import router as llm_router
from app.llm.pricing import estimate_cost
from app.llm.structured import text_of
from app.retry import retry_count
from app.skills.loader import load_skills
from app.sources.calendar import sample_day
from app.sources.geo import reverse_geocode

api = APIRouter()
SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n")


# --- helpers --------------------------------------------------------------------
def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def sources_of(state: BriefState) -> dict[str, SourceRef]:
    refs: dict[str, SourceRef] = {}
    if w := state.weather:
        detail = f"{w.temp_c:.0f}°C {w.condition}, high {w.high_c:.0f}° / low {w.low_c:.0f}°, " \
                 f"rain {w.precip_prob_pct}%, gusts {w.wind_gust_kmh:.0f} km/h"
        if w.alerts:
            detail += " | " + " | ".join(w.alerts)
        refs[w.id] = SourceRef(kind="weather", label=f"Weather · {w.location}", detail=detail)
    for n in state.news:
        refs[n.id] = SourceRef(kind="news", label=n.source or "News", detail=n.title, url=n.url)
    for e in state.events:
        refs[e.id] = SourceRef(kind="event", label=f"{e.start} {e.title}", detail=e.location or "")
    return refs


@contextmanager
def usage_tracking():
    """Collect token usage (all LLM calls in the block) and tool-retry counts for the usage panel."""
    counts: dict[str, int] = {}
    token = retry_count.set(counts)
    try:
        with get_usage_metadata_callback() as cb:
            yield cb, counts
    finally:
        retry_count.reset(token)


def build_usage(cb, counts: dict, provider: str | None, node_ms: dict | None = None,
                tone_reason: str | None = None) -> Usage:
    order = llm_router.provider_order(provider)
    primary = get_settings().model_for(order[0]) if order else "none"
    models, total, unknown = [], 0.0, False
    for name, meta in (cb.usage_metadata or {}).items():
        cost = estimate_cost(name, meta.get("input_tokens", 0), meta.get("output_tokens", 0))
        unknown |= cost is None
        total += cost or 0
        models.append(ModelUsage(model=name, input_tokens=meta.get("input_tokens", 0),
                                 output_tokens=meta.get("output_tokens", 0), est_cost_usd=cost))
    return Usage(
        requested_provider=order[0] if order else "none",
        primary_model=primary,
        fallback_used=any(not m.model.startswith(primary) for m in models),
        models=models,
        total_est_cost_usd=None if unknown and not total else round(total, 6),
        node_ms=node_ms or {},
        tool_retries=counts,
        tone_reason=tone_reason,
    )


def brief_response(thread_id: str, state: BriefState, usage: Usage) -> BriefResponse:
    return BriefResponse(
        thread_id=thread_id,
        location=state.location.name if state.location else None,
        brief=state.brief.text if state.brief else "",
        cited_ids=state.brief.cited_ids if state.brief else [],
        sources=sources_of(state),
        ranked=state.ranked,
        tone=state.tone,
        errors=state.errors,
        guard_report=state.guard_report,
        usage=usage,
    )


async def _final_state(graph, thread_id: str) -> BriefState:
    snapshot = await graph.aget_state(_config(thread_id))
    if not snapshot or not snapshot.values:
        raise HTTPException(404, "unknown thread_id")
    return BriefState.model_validate(snapshot.values)


logger = logging.getLogger("api")


# --- routes ---------------------------------------------------------------------
@api.get("/healthz")
async def healthz(request: Request) -> dict:
    return {
        "status": "ok",
        "providers": llm_router.available_providers(),
        "checkpointer": type(request.app.state.checkpointer).__name__,
        "mock_data": get_settings().mock_data,
    }


@api.get("/providers", response_model=ProvidersResponse)
async def providers() -> ProvidersResponse:
    order = llm_router.available_providers()
    return ProvidersResponse(
        providers=order,
        default=order[0] if order else "",
        skills=[{"name": s.meta.name, "description": s.meta.description} for s in load_skills().values()],
        sample_events=sample_day(),
    )


@api.get("/locate", response_model=Location)
async def locate(lat: float = Query(ge=-90, le=90), lon: float = Query(ge=-180, le=180)) -> Location:
    """City name for browser coordinates, so the page can show it before the brief runs (result is cached)."""
    return await reverse_geocode(lat, lon)


@api.post("/brief", response_model=BriefResponse)
async def brief(req: BriefRequest, request: Request) -> BriefResponse:
    graph = request.app.state.graph
    thread_id = uuid.uuid4().hex
    with usage_tracking() as (cb, counts):
        await graph.ainvoke(BriefState(request=BriefInput(**req.model_dump())), _config(thread_id))
        state = await _final_state(graph, thread_id)
        usage = build_usage(cb, counts, req.provider, state.node_ms,
                            state.tone.reason if state.tone else None)
    return brief_response(thread_id, state, usage)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


@api.post("/brief/stream")
async def brief_stream(req: BriefRequest, request: Request) -> StreamingResponse:
    """SSE events: status (node finished), token (guarded sentence), reset (rewrite), final, error."""
    graph = request.app.state.graph
    thread_id = uuid.uuid4().hex

    async def events() -> AsyncIterator[str]:
        buffer = ""
        fetched: dict = {}  # weather/news/events as the fetch nodes return them
        known: set[str] | None = None  # valid source ids, computed once write_brief starts

        def emit_sentences(final: bool = False) -> list[str]:
            # Each complete sentence passes the output_stream guardrails before it leaves the server.
            nonlocal buffer
            parts = SENTENCE_END.split(buffer)
            buffer = "" if final else parts.pop()
            out = []
            for sentence in parts:
                if sentence.strip():
                    cleaned, _ = run("output_stream", clean_citations(sentence, known or set()).text,
                                     raise_on_block=False)
                    out.append(_sse({"type": "token", "text": cleaned + " "}))
            return out

        with usage_tracking() as (cb, counts):
            try:
                async for mode, chunk in graph.astream(
                    BriefState(request=BriefInput(**req.model_dump())), _config(thread_id),
                    stream_mode=["updates", "messages"],
                ):
                    if mode == "updates":
                        for node, update in chunk.items():
                            yield _sse({"type": "status", "node": node})
                            fetched |= {k: v for k, v in (update or {}).items() if k in ("weather", "news", "events")}
                            if node == "output_guard" and (update or {}).get("rewrite_reason"):
                                buffer = ""
                                yield _sse({"type": "reset", "reason": update["rewrite_reason"]})
                    else:
                        message, meta = chunk
                        if meta.get("langgraph_node") == "write_brief":
                            if known is None:
                                # from the stream, not the checkpoint: checkpoints are saved in the background and lag
                                known = valid_ids(BriefState(request=BriefInput(**req.model_dump()), **fetched))
                            buffer += text_of(message.content)
                            for ev in emit_sentences():
                                yield ev
                for ev in emit_sentences(final=True):
                    yield ev
                state = await _final_state(graph, thread_id)
                usage = build_usage(cb, counts, req.provider, state.node_ms,
                                    state.tone.reason if state.tone else None)
                yield _sse({"type": "final", "data": brief_response(thread_id, state, usage).model_dump()})
            except GuardrailBlocked as exc:
                yield _sse({"type": "error", "error": "guardrail_blocked", "detail": exc.reason})
            except Exception as exc:
                logger.exception("brief stream failed", extra={"thread_id": thread_id})
                yield _sse({"type": "error", "error": type(exc).__name__, "detail": "brief generation failed"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@api.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest, request: Request) -> AskResponse:
    state = await _final_state(request.app.state.graph, req.thread_id)
    with usage_tracking() as (cb, counts):
        answer, report = await answer_question(state, req.question, req.provider)
        usage = build_usage(cb, counts, req.provider or state.request.provider)
    refs = sources_of(state)
    return AskResponse(answer=answer.text, cited_ids=answer.cited_ids,
                       sources={k: v for k, v in refs.items() if k in answer.cited_ids},
                       guard_report=report, usage=usage)
