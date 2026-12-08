"""Breaking-news signals: cluster the same story across outlets, then score each cluster.

Pure functions (no I/O) so the rules are unit-testable without an LLM. The LLM makes the
final priority call in `prioritize` and may overrule a score (e.g. a "breaking" celebrity rumour).
"""

import re
from datetime import UTC, datetime, timedelta

from app.domain.models import NewsItem

_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "at", "by", "with", "as",
    "after", "from", "its", "it", "be", "has", "have", "was", "will", "new", "says", "say",
}
_WORDING = re.compile(r"\b(breaking|live|just in|developing|urgent)\b", re.I)
_EPOCH = datetime.min.replace(tzinfo=UTC)

RECENT = timedelta(hours=3)
SIMILARITY = 0.5


def tokens(title: str) -> set[str]:
    title = title.rsplit(" - ", 1)[0]  # Google News appends " - Outlet"
    return {w for w in re.findall(r"[a-z0-9']+", title.lower()) if w not in _STOP and len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def cluster(items: list[NewsItem]) -> list[list[NewsItem]]:
    """Group items that are the same story (title token Jaccard >= 0.5 against the group)."""
    groups: list[tuple[set[str], list[NewsItem]]] = []
    for item in items:
        t = tokens(item.title)
        for group_tokens, members in groups:
            if jaccard(t, group_tokens) >= SIMILARITY:
                members.append(item)
                group_tokens |= t
                break
        else:
            groups.append((t, [item]))
    return [members for _, members in groups]


def is_recent(item: NewsItem, now: datetime) -> bool:
    return item.published is not None and now - item.published <= RECENT


def score_cluster(members: list[NewsItem], now: datetime) -> NewsItem:
    """Merge one story's cluster into its newest item, with breaking_score and readable evidence."""
    rep = max(members, key=lambda i: i.published or _EPOCH)
    outlets = {m.source or m.url for m in members}
    recent_outlets = {m.source or m.url for m in members if is_recent(m, now)}
    in_top = any(m.in_top_stories for m in members)

    signals, total = [], 0.0
    if len(recent_outlets) >= 3:
        total += 3.0
        signals.append(f"coverage burst: {len(recent_outlets)} outlets in 3h")
    if is_recent(rep, now):
        total += 2.0
        signals.append("published < 3h ago")
    if in_top:
        total += 1.5
        signals.append("in national top stories")
    if _WORDING.search(rep.title):
        total += 0.5
        signals.append("breaking wording")
    return rep.model_copy(update={
        "outlets": len(outlets),
        "in_top_stories": in_top,
        "topic": rep.topic or next((m.topic for m in members if m.topic), ""),
        "breaking_score": total,
        "signals": signals,
    })


def rank(items: list[NewsItem], now: datetime | None = None) -> list[NewsItem]:
    """Cluster, score, sort by score then recency."""
    now = now or datetime.now(UTC)
    scored = [score_cluster(m, now) for m in cluster(items)]
    scored.sort(key=lambda i: (i.breaking_score, i.published or _EPOCH), reverse=True)
    return scored
