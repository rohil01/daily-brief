"""plan_queries: free-text interests -> Google News queries (LLM), falling back to the raw interests."""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.cache import ttl_cache
from app.config import get_settings
from app.domain.models import BriefState, NewsQuery, QueryPlan
from app.graph import prompts
from app.graph.nodes import timed
from app.llm.structured import call_structured
from app.logs import log

logger = logging.getLogger("graph")


def fallback_queries(interests: list[str]) -> list[NewsQuery]:
    return [NewsQuery(interest=i, q=f"{i} when:1d") for i in interests]


@ttl_cache(lambda: 3600)
async def _plan(interests: tuple[str, ...], provider: str | None) -> list[NewsQuery]:
    max_q = get_settings().max_news_queries
    plan = await call_structured(QueryPlan, [
        SystemMessage(prompts.PLAN_QUERIES.format(max_queries=max_q)),
        HumanMessage("Interests:\n" + "\n".join(f"- {i}" for i in interests)),
    ], provider)
    return plan.queries[:max_q]


@timed
async def plan_queries(state: BriefState) -> dict:
    interests = state.request.interests
    if not interests:
        return {"queries": []}
    try:
        queries = await _plan(tuple(interests), state.request.provider)
        return {"queries": queries or fallback_queries(interests)}
    except Exception as exc:  # the planner never stops a brief
        log(logger, "plan_queries fell back to raw interests", logging.WARNING, error=type(exc).__name__)
        return {"queries": fallback_queries(interests)[: get_settings().max_news_queries]}
