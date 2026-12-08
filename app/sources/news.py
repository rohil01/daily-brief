"""News: Google News RSS (per-interest search, national top stories, local), parsed with feedparser."""

import asyncio
import calendar
from datetime import UTC, datetime

import feedparser

from app.cache import ttl_cache
from app.config import get_settings
from app.domain.models import NewsItem, NewsQuery
from app.retry import transient_retry
from app.sources import fixtures, http

SEARCH_URL = "https://news.google.com/rss/search"
TOP_URL = "https://news.google.com/rss"


def locale(country_code: str | None) -> dict[str, str]:
    # shortcut: English-only editions; map country -> language when adding i18n.
    gl = (country_code or "US").upper()
    return {"hl": f"en-{gl}", "gl": gl, "ceid": f"{gl}:en"}


def parse_feed(xml: str, topic: str, top: bool = False) -> list[NewsItem]:
    feed = feedparser.parse(xml)
    items = []
    for e in feed.entries:
        published = None
        if getattr(e, "published_parsed", None):
            published = datetime.fromtimestamp(calendar.timegm(e.published_parsed), tz=UTC)
        source = getattr(getattr(e, "source", None), "title", None) or ""
        items.append(NewsItem(title=e.get("title", "").strip(), url=e.get("link", ""), source=source,
                              published=published, topic=topic, in_top_stories=top))
    return [i for i in items if i.title and i.url]


@ttl_cache(lambda: get_settings().news_cache_ttl_s)
@transient_retry
async def _fetch(url: str, q: str | None, hl: str, gl: str, ceid: str) -> str:
    params = {"hl": hl, "gl": gl, "ceid": ceid}
    if q:
        params["q"] = q
    return (await http.get(url, **params)).text


async def get_news(queries: list[NewsQuery], country_code: str | None, city: str | None) -> list[NewsItem]:
    """Fetch every query plus top stories and local news concurrently. Failed feeds are skipped."""
    if fixtures.enabled():
        return fixtures.news()
    s = get_settings()
    loc = locale(country_code)
    jobs: list[tuple[str, str | None, str, bool]] = [(SEARCH_URL, q.q, q.interest, False) for q in queries]
    jobs.append((TOP_URL, None, "top stories", True))
    if city:
        jobs.append((SEARCH_URL, f'"{city}" when:1d', "local", False))

    results = await asyncio.gather(*(_fetch(url, q, **loc) for url, q, _, _ in jobs), return_exceptions=True)
    items: list[NewsItem] = []
    failed = 0
    for (_, _, topic, top), res in zip(jobs, results, strict=True):
        if isinstance(res, Exception):
            failed += 1
            continue
        items.extend(parse_feed(res, topic, top)[: s.news_items_per_query])
    if failed == len(jobs):
        raise RuntimeError("all news feeds failed")
    return items
