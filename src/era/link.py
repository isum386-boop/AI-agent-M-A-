"""Join the AI's forecasts to the regression's: does reading the filings add anything?

The regression sees a handful of numbers. The AI reads the text: guidance, tone, one-off
items. Three questions, in rising order of interest:
  1. Is the AI better than the regression?
  2. Is the average of the two better than the regression alone?
  3. Holding the regression's forecast fixed, does a higher AI forecast still mean a higher
     chance of success? If yes, the AI knows something the numbers miss, even if it is the
     worse forecaster overall.

This runs on your own computer and reports averages only. The AI never sees I/B/E/S data: it
answers from public filings, and its answers are matched with the outcomes here.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

from .config import ModelSpec
from .regression import Plan, effects
from .scoring import exposure, metrics
from .stats import mean_ci
from .tasks import Task, quarter_of

MATCH_DAYS = 15  # I/B/E/S rounds a quarter's end to the end of the month
BOTH = Plan({"regression": ("the regression's forecast", 1, ""), "ai": ("the AI's forecast", 1, "")}, "")


def load_rows(run_dir: Path) -> tuple[list[dict], str]:
    path = run_dir / "predictions.jsonl"
    if not path.exists():
        raise ValueError(f"No run called {run_dir.name}. Use the --name you gave `era run`.")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l]
    return rows, rows[0].get("question", "last_year") if rows else "last_year"


def _log_odds(p: float) -> float:
    return math.log(p / (1 - p))


def ranking(ps: list[float], ys: list[int]) -> float | None:
    """Pick one success and one failure at random: how often did the success get the higher
    forecast? 0.5 is guessing, 1 is perfect. Unlike Brier, it ignores being too optimistic or
    pessimistic across the board. (Also known as AUC.)"""
    wins, losses = [p for p, y in zip(ps, ys) if y], [p for p, y in zip(ps, ys) if not y]
    if not wins or not losses:
        return None
    return sum((w > l) + 0.5 * (w == l) for w in wins for l in losses) / (len(wins) * len(losses))


def link(rows: list[dict], tasks: list[Task], regression: dict[str, float],
         models: dict[str, ModelSpec]) -> dict:
    by_firm: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        if t.label is not None and t.task_id in regression:
            by_firm[t.ticker].append(t)
    matched: list[tuple[Task, float]] = []
    no_match = seen = 0
    for r in rows:
        if r["p"] is None:
            continue
        end = date.fromisoformat(r["period_end"])
        t = min(by_firm[r["ticker"]], key=lambda t: abs((t.period_end - end).days), default=None)
        if t is None or abs((t.period_end - end).days) > MATCH_DAYS:
            no_match += 1
        elif any(exposure({**r, "reported_on": t.reported_on.isoformat()}, models.get(m["model_key"])) != "unseen"
                 for m in r["members"]):
            seen += 1
        else:
            matched.append((t, r["p"]))
    if len(matched) < 30:
        raise ValueError(f"Only {len(matched)} forecasts are usable ({seen} left out because the AI might have "
                         f"seen the result, {no_match} without a match). At least 30 are needed.")

    chosen = [t for t, _ in matched]
    ys = [t.label for t in chosen]
    ps = {"regression": [regression[t.task_id] for t in chosen], "AI": [p for _, p in matched]}
    ps["average of the two"] = [(a + b) / 2 for a, b in zip(ps["regression"], ps["AI"])]
    clusters = {"firms": [t.ticker for t in chosen], "quarters": [quarter_of(t.period_end) for t in chosen]}

    def versus(name: str) -> dict:
        return mean_ci([(a - y) ** 2 - (b - y) ** 2 for a, b, y in zip(ps[name], ps["regression"], ys)], clusters)
    joint = effects(chosen, {t.task_id: {"regression": _log_odds(a), "ai": _log_odds(b)}
                             for t, a, b in zip(chosen, ps["regression"], ps["AI"])}, 0.01, BOTH)
    adds = {k: joint[1][k] for k in ("points", "ci95")}
    verdict = ("the AI adds information the regression misses" if adds["ci95"][0] > 0
               else "a higher AI forecast means a LOWER chance, given the regression" if adds["ci95"][1] < 0
               else "no clear sign that the AI adds anything")
    return {"tasks": len(chosen), "quarters": len(set(clusters["quarters"])),
            "left_out_may_have_seen": seen, "left_out_no_match": no_match,
            "share_yes": round(sum(ys) / len(ys), 3),
            "average_forecast": {k: round(sum(v) / len(v), 3) for k, v in ps.items()},
            "ranking": {k: round(r, 3) if (r := ranking(v, ys)) is not None else None for k, v in ps.items()},
            "scores": {k: metrics(v, ys) for k, v in ps.items()},
            "ai_minus_regression": versus("AI"), "average_minus_regression": versus("average of the two"),
            "does_ai_add_anything": adds, "verdict": verdict}
