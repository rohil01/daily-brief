"""Run the evals: every saved day through the real graph and LLM, scored and timed.

    uv run python -m evals.run                    # all days, 1 run each
    uv run python -m evals.run --runs 3           # repeat to see LLM variance
    uv run python -m evals.run --save-baseline    # accept current scores as the regression baseline

Exits 1 if grounding or the check pass rate fell below the baseline by more than the tolerance.
Costs real tokens (about $0.01 per day per run with gpt-5.4-mini, judge included).
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from app.api.routes import build_usage, usage_tracking
from app.domain.models import Answer, BriefInput, BriefState
from app.graph.builder import build_graph
from app.graph.nodes.ask import answer_question
from app.graph.nodes.queries import _plan
from app.guardrails import GuardrailBlocked
from evals.days import load_days, replay
from evals.scoring import checks, grounding_score, judge

ROOT = Path(__file__).parent
BASELINE = ROOT / "baseline.json"
RESULTS = ROOT / "results" / "latest.json"
GROUNDING_TOLERANCE = 0.08  # 5 identical 15-brief runs ranged 0.81-0.87; a tighter gate fails on noise
PASS_RATE_TOLERANCE = 0.10  # allowed drop in check pass rate


async def run_day(graph, day: dict, provider: str | None, judge_provider: str | None, run_no: int) -> dict:
    replay(day)
    _plan.cache_clear()  # plan_queries is cached per interest string; clear it so every run pays the same calls
    with usage_tracking() as (cb, counts):
        t0 = time.perf_counter()
        result = await graph.ainvoke(BriefState(request=BriefInput(**day["request"], provider=provider)),
                                     {"configurable": {"thread_id": f"{day['name']}-{run_no}"}})
        brief_s = time.perf_counter() - t0
        usage = build_usage(cb, counts, provider)
    state = BriefState.model_validate(result)

    with usage_tracking() as (cb, counts):
        t0 = time.perf_counter()
        verdict = await judge(state, judge_provider)
        judge_s = time.perf_counter() - t0
        judge_usage = build_usage(cb, counts, judge_provider)

    qa = []
    for q in day.get("questions", []):
        with usage_tracking() as (cb, counts):
            t0 = time.perf_counter()
            try:
                answer, _ = await answer_question(state, q["q"], provider)
            except GuardrailBlocked as exc:  # an input guard refused it before the model saw it
                answer = Answer(text=f"[blocked by {exc.guard}]", out_of_scope=True)
            qa_s = time.perf_counter() - t0
            qa_usage = build_usage(cb, counts, provider)
        ok = answer.out_of_scope if q.get("out_of_scope") else (
            not answer.out_of_scope and bool(set(answer.cited_ids) & set(q.get("expect_cite_any", answer.cited_ids))))
        qa.append({"q": q["q"], "ok": ok, "answer": answer.text, "s": round(qa_s, 2),
                   "cost": qa_usage.total_est_cost_usd})

    rules = checks(state, day.get("expect", {}))
    rewrites = [r for r in state.guard_report if r["stage"] == "output" and r["action"] == "block"]
    return {
        "day": day["name"], "run": run_no,
        "brief": state.brief.text if state.brief else "",
        "ranked": [(r.id, r.priority) for r in state.ranked[:5]],
        "tone": state.tone.skill if state.tone else None,
        "checks": rules,
        "grounding": grounding_score(verdict),
        "claims": [c.model_dump() for c in verdict.claims],
        "priority_judge": verdict.priority_ok,  # reported, not gated: the judge's priority opinion is noisy
        "priority_note": verdict.priority_note,
        "rewrites": state.attempts - 1,
        "rewrite_reasons": [f"{r['guard']}: {r['reason']}" for r in rewrites],
        "brief_s": round(brief_s, 2),
        "tokens": sum(m.input_tokens + m.output_tokens for m in usage.models),
        "cost": usage.total_est_cost_usd,
        "judge_s": round(judge_s, 2),
        "judge_cost": judge_usage.total_est_cost_usd,
        "qa": qa,
    }


def _rate(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def summarize(rows: list[dict], questions_per_day: int) -> dict:
    checks_all = [ok for r in rows for ok in r["checks"].values()]
    grounded = [r["grounding"] for r in rows if r["grounding"] is not None]
    qa = [q for r in rows for q in r["qa"]]
    costs = [r["cost"] or 0 for r in rows]
    qa_costs = [q["cost"] or 0 for q in qa if not q.get("skipped")]
    brief_s = sorted(r["brief_s"] for r in rows)
    mean_cost, mean_qa = statistics.mean(costs), (statistics.mean(qa_costs) if qa_costs else 0.0)
    per_user_day = mean_cost + questions_per_day * mean_qa
    return {
        "briefs": len(rows),
        "check_pass_rate": round(sum(checks_all) / len(checks_all), 3) if checks_all else None,
        # same check set across rounds: the day labels only, without the opener check added in round 2
        "label_check_pass_rate": _rate([ok for r in rows for k, ok in r["checks"].items()
                                        if k != "leads_with_top_item"]),
        "opener_ok_rate": _rate([r["checks"]["leads_with_top_item"] for r in rows]),
        "grounding_mean": round(statistics.mean(grounded), 3) if grounded else None,
        "uncited_claims": sum(c["verdict"] == "uncited" for r in rows for c in r["claims"]),
        "qa_pass_rate": round(sum(q["ok"] for q in qa) / len(qa), 3) if qa else None,
        "judge_priority_ok_rate": round(sum(r["priority_judge"] for r in rows) / len(rows), 3),
        "rewrite_rate": round(sum(r["rewrites"] > 0 for r in rows) / len(rows), 3),
        "rewrites_by_check": dict(Counter(r.split(":")[0] for row in rows for r in row["rewrite_reasons"])),
        "brief_latency_s": {"p50": round(statistics.median(brief_s), 2), "max": brief_s[-1]},
        "brief_tokens_mean": round(statistics.mean(r["tokens"] for r in rows)),
        "brief_cost_usd_mean": round(mean_cost, 5),
        "qa_latency_s_p50": round(statistics.median(q["s"] for q in qa), 2) if qa else None,
        "qa_cost_usd_mean": round(mean_qa, 5),
        "judge_latency_s_p50": round(statistics.median(r["judge_s"] for r in rows), 2),
        "judge_cost_usd_mean": round(statistics.mean(r["judge_cost"] or 0 for r in rows), 5),
        "cost_per_user_day_usd": round(per_user_day, 5),
        "cost_per_user_day_assumes": f"1 brief + {questions_per_day} questions",
    }


async def run_all(days: list[dict], runs: int = 1, provider: str | None = None,
                  judge_provider: str | None = None) -> list[dict]:
    graph = build_graph(MemorySaver())
    rows = []
    for day in days:
        for n in range(1, runs + 1):
            print(f"running {day['name']} #{n}...", flush=True)
            rows.append(await run_day(graph, day, provider, judge_provider, n))
    return rows


def save_results(rows: list[dict], summary: dict) -> None:
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")


def compare(summary: dict, baseline: dict) -> list[str]:
    failures = []
    for key, tol in (("grounding_mean", GROUNDING_TOLERANCE), ("check_pass_rate", PASS_RATE_TOLERANCE)):
        now, before = summary.get(key), baseline.get(key)
        if now is not None and before is not None and now < before - tol:
            failures.append(f"{key} fell from {before} to {now} (tolerance {tol})")
    return failures


def print_report(rows: list[dict], summary: dict) -> None:
    print(f"\n{'day':<22}{'run':>4}{'ground':>8}{'checks':>9}{'Q&A':>6}{'brief s':>9}{'cost $':>10}{'rw':>4}  failed")
    for r in rows:
        failed = [k for k, ok in r["checks"].items() if not ok]
        failed += [f"qa:{q['q'][:20]}" for q in r["qa"] if not q["ok"]]
        g = "-" if r["grounding"] is None else f"{r['grounding']:.2f}"
        passed = f"{sum(r['checks'].values())}/{len(r['checks'])}"
        qa = f"{sum(q['ok'] for q in r['qa'])}/{len(r['qa'])}"
        print(f"{r['day']:<22}{r['run']:>4}{g:>8}{passed:>9}{qa:>6}{r['brief_s']:>9}"
              f"{r['cost'] or 0:>10.5f}{r['rewrites']:>4}  "
              f"{', '.join(failed)}")
    print("\n" + json.dumps(summary, indent=2))


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="*", help="day names (default: all)")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--provider", help="provider for the brief (default: LLM_PROVIDER)")
    ap.add_argument("--judge-provider", help="judge with a different provider to avoid self-grading bias")
    ap.add_argument("--questions-per-day", type=int, default=3, help="for the cost-per-user-per-day figure")
    ap.add_argument("--save-baseline", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    days = load_days(args.days)
    if not days:
        print("no saved days found in evals/days/")
        return 1
    rows = await run_all(days, args.runs, args.provider, args.judge_provider)
    summary = summarize(rows, args.questions_per_day)
    print_report(rows, summary)
    save_results(rows, summary)
    print(f"\nfull results: {RESULTS}")

    if args.save_baseline:
        BASELINE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"baseline saved: {BASELINE}")
        return 0
    if BASELINE.exists():
        failures = compare(summary, json.loads(BASELINE.read_text(encoding="utf-8")))
        for f in failures:
            print(f"REGRESSION: {f}")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
