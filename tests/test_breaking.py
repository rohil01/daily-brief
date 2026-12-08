from datetime import UTC, datetime, timedelta

from app.domain.models import NewsItem
from app.sources.breaking import cluster, rank

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)


def item(title, source, minutes_ago, top=False):
    return NewsItem(title=f"{title} - {source}", url=f"https://x/{source}/{minutes_ago}", source=source,
                    published=NOW - timedelta(minutes=minutes_ago), in_top_stories=top)


def test_same_story_from_three_outlets_is_one_cluster():
    items = [
        item("Magnitude 6.1 earthquake strikes off Washington coast, tsunami watch issued", "Reuters", 30),
        item("Tsunami watch issued after 6.1 earthquake off Washington coast", "AP", 45),
        item("Washington coast earthquake 6.1 triggers tsunami watch", "Seattle Times", 60),
        item("Mortgage rates dip to 6.1% for first time since spring", "CNBC", 30),
    ]
    groups = cluster(items)
    assert sorted(len(g) for g in groups) == [1, 3]


def test_burst_cluster_outranks_lone_old_story():
    items = [
        item("Seahawks activate cornerback before divisional game", "ESPN", 600),
        item("Magnitude 6.1 earthquake strikes off Washington coast, tsunami watch issued", "Reuters", 30, top=True),
        item("Tsunami watch issued after 6.1 earthquake off Washington coast", "AP", 45),
        item("Washington coast earthquake 6.1 triggers tsunami watch", "Seattle Times", 60),
    ]
    ranked = rank(items, NOW)
    top = ranked[0]
    assert "earthquake" in top.title.lower()
    assert top.outlets == 3
    assert top.breaking_score >= 6.5  # burst 3 + recent 2 + top stories 1.5
    assert any("coverage burst" in s for s in top.signals)
    assert ranked[-1].breaking_score == 0


def test_breaking_wording_is_a_weak_signal():
    ranked = rank([item("BREAKING: celebrity spotted at cafe", "Tabloid", 600)], NOW)
    assert ranked[0].breaking_score == 0.5
