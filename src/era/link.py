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

import numpy as np

from .config import ModelSpec
from .regression import Logit, Plan, effects
from .scoring import exposure, metrics
from .stats import mean_ci
from .tasks import Task, quarter_of

MIN_HISTORY = 60  # past results needed before correcting a forecast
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


def recalibrate(tasks: list[Task], ps: list[float]) -> tuple[dict[str, float], dict[str, float]]:
    """Correct a forecaster that is always too gloomy (or too cheerful), using its own past.

    For each quarter, fit   chance of success = logistic(a + b x log-odds of its forecast)
    on its earlier forecasts whose results are already out, then apply that to the new ones.
    `a` shifts every forecast up or down; `b` stretches or shrinks them. It can fix how high
    the forecasts are, but not which firm is ranked above which.

    Returns (corrected forecasts, the past success rate on its own), for quarters with enough
    history. The second shows whether anything is left once the gloom is gone.
    """
    quarters: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(tasks):
        quarters[quarter_of(t.period_end)].append(i)
    fixed, rate = {}, {}
    for idx in quarters.values():
        first = min(tasks[i].as_of for i in idx)
        past = [i for i, t in enumerate(tasks) if t.reported_on < first]
        if len(past) < MIN_HISTORY:
            continue
        x = np.array([[_log_odds(p)] for p in ps])
        y = np.array([tasks[i].label for i in past], dtype=float)
        model = Logit(1.0).fit(x[past], y)
        for i, p in zip(idx, model.predict(x[idx])):
            fixed[tasks[i].task_id], rate[tasks[i].task_id] = float(p), (y.sum() + 1) / (len(y) + 2)
    return fixed, rate


def _after_recalibration(tasks: list[Task], ps: list[float], regression: dict[str, float]) -> dict | None:
    fixed, rate = recalibrate(tasks, ps)
    keep = [(t, p) for t, p in zip(tasks, ps) if t.task_id in fixed]
    if len(keep) < 30:
        return None
    ys = [t.label for t, _ in keep]
    clusters = {"firms": [t.ticker for t, _ in keep], "quarters": [quarter_of(t.period_end) for t, _ in keep]}
    sets = {"regression": [regression[t.task_id] for t, _ in keep], "AI, corrected": [fixed[t.task_id] for t, _ in keep],
            "past beat rate only": [rate[t.task_id] for t, _ in keep], "AI, as it came": [p for _, p in keep]}

    def gap(a: str, b: str) -> dict:
        return mean_ci([(p - y) ** 2 - (q - y) ** 2 for p, q, y in zip(sets[a], sets[b], ys)], clusters)
    return {"tasks": len(keep), "scores": {k: metrics(v, ys) for k, v in sets.items()},
            "corrected_minus_regression": gap("AI, corrected", "regression"),
            "corrected_minus_past_rate": gap("AI, corrected", "past beat rate only")}


def information_added(tasks: list[Task], regression: list[float], ai: list[float]) -> dict:
    """Between two tasks the regression rates equally, how much likelier is success for the one
    the AI rates one standard deviation higher? In percentage points."""
    joint = effects(tasks, {t.task_id: {"regression": _log_odds(a), "ai": _log_odds(b)}
                            for t, a, b in zip(tasks, regression, ai)}, 0.01, BOTH)
    return {k: joint[1][k] for k in ("points", "ci95")}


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
    adds = information_added(chosen, ps["regression"], ps["AI"])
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
            "does_ai_add_anything": adds, "verdict": verdict,
            "after_recalibration": _after_recalibration(chosen, ps["AI"], regression)}
