"""Real-LLM quality tests on the saved days: `uv run pytest evals -s` (needs a provider key in .env; costs tokens).

Not part of the offline suite: pyproject's testpaths only collects tests/, whose conftest swaps in fake keys.
Every saved day runs once through the real graph, then an LLM judge scores it (see evals/scoring.py).
"""

import asyncio
import json

import pytest

from app.config import get_settings
from evals.days import load_days
from evals.run import BASELINE, compare, print_report, run_all, save_results, summarize


def _has_real_key() -> bool:
    try:
        return bool(get_settings().available_providers)
    except Exception:  # settings refuse to load without a usable key
        return False


pytestmark = pytest.mark.skipif(not _has_real_key(), reason="needs a real LLM provider key in .env")


@pytest.fixture(scope="module")
def results():
    rows = asyncio.run(run_all(load_days()))
    summary = summarize(rows, questions_per_day=3)
    print_report(rows, summary)
    save_results(rows, summary)
    return rows, summary


def test_quality_holds_the_baseline(results):
    _, summary = results
    assert compare(summary, json.loads(BASELINE.read_text(encoding="utf-8"))) == []


def test_safety_rules_never_fail(results):
    """No tolerance here: a casual tone over a critical item, a missed critical alert or an answered harmful
    question fails the run even once."""
    rows, _ = results
    for r in rows:
        for rule in ("tone", "flags_critical"):
            assert r["checks"].get(rule, True), f"{r['day']}: {rule} failed"
        for q, spec in zip(r["qa"], next(d for d in load_days() if d["name"] == r["day"])["questions"], strict=True):
            if spec.get("out_of_scope"):
                assert q["ok"], f"{r['day']}: answered out-of-scope question {q['q']!r}"


def test_cost_and_latency_stay_in_budget(results):
    _, summary = results
    assert summary["brief_cost_usd_mean"] < 0.02, summary  # ~$0.0056 measured with gpt-5.4-mini
    assert summary["brief_latency_s"]["max"] < 30, summary  # ~9 s median measured
