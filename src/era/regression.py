"""A logistic regression that forecasts EPS direction: the no-AI benchmark.

P(EPS up) = logistic(intercept + sum of weight x standardised feature)

Tested walk-forward: to forecast a quarter, fit only on results already published before
that quarter's first forecast date, then move on. A small ridge penalty shrinks the weights,
because early on there are few quarters to learn from.

Two targets, each with a plan fixed and committed before its test was run:

  BEAT_LAST_YEAR   features and penalty chosen on quarters up to 2017 only; tested on every
                   quarter from 2018, once. Main question: a lower Brier score than the
                   persistence rule?
  BEAT_ANALYSTS    features, penalty and test period written down before any I/B/E/S data
                   had been seen. Main question: a lower Brier score than each firm's own
                   record of beating analysts?
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np

from .features import CONSENSUS_FEATURES, FEATURES, TOUGH_FEATURES
from .scoring import baselines, brier, metrics
from .stats import _cluster_variance, mean_ci, t_critical
from .tasks import Task, quarter_of

DEV_END = date(2017, 12, 31)   # every modelling choice was made on quarters up to here
PENALTY = 3.0                  # Brier was flat from 0.1 to 10 there (0.2162 to 0.2167)
MIN_TRAINING_TASKS = 200


@dataclass(frozen=True)
class Plan:
    features: dict[str, tuple[str, int, str]]
    rival: str  # the rule of thumb it has to beat


BEAT_LAST_YEAR = Plan(FEATURES, "persistence")
BEAT_LAST_YEAR_TOUGH = Plan(TOUGH_FEATURES, "persistence")  # fairness check for `era link --tough`
BEAT_ANALYSTS = Plan(CONSENSUS_FEATURES, "firm_base_rate")


def _matrix(tasks: list[Task], features: dict[str, dict]) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in features[t.task_id].values()]
                     for t in tasks], dtype=float)


class Logit:
    def __init__(self, penalty: float):
        self.penalty = penalty

    def _design(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.sd
        return np.column_stack([np.ones(len(x)), np.where(np.isnan(z), 0.0, z)])  # missing = average

    def fit(self, x: np.ndarray, y: np.ndarray) -> "Logit":
        known = [col[~np.isnan(col)] for col in x.T]  # a feature can be missing for every task
        self.mean = np.array([c.mean() if len(c) else 0.0 for c in known])
        self.sd = np.array([c.std() if len(c) and c.std() > 0 else 1.0 for c in known])
        d = self._design(x)
        ridge = self.penalty * np.eye(d.shape[1])
        ridge[0, 0] = 0.0  # never shrink the intercept
        self.beta = np.zeros(d.shape[1])
        for _ in range(100):  # Newton's method
            p = 1 / (1 + np.exp(-d @ self.beta))
            grad = d.T @ (y - p) - ridge @ self.beta
            self.hessian = (d * (p * (1 - p))[:, None]).T @ d + ridge
            step = np.linalg.solve(self.hessian, grad)
            self.beta += step
            if np.abs(step).max() < 1e-10:
                break
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.clip(1 / (1 + np.exp(-self._design(x) @ self.beta)), 0.01, 0.99)


def walk_forward(tasks: list[Task], features: dict[str, dict], penalty: float,
                 start: date, end: date) -> dict[str, float]:
    """task_id -> probability, for quarters ending in (start, end]."""
    groups: dict[str, list[Task]] = defaultdict(list)
    for t in tasks:
        if start < t.period_end <= end:
            groups[quarter_of(t.period_end)].append(t)
    out: dict[str, float] = {}
    for group in groups.values():
        first = min(t.as_of for t in group)
        train = [t for t in tasks if t.label is not None and t.reported_on < first]
        if len(train) < MIN_TRAINING_TASKS:
            continue
        model = Logit(penalty).fit(_matrix(train, features),
                                   np.array([t.label for t in train], dtype=float))
        for t, p in zip(group, model.predict(_matrix(group, features))):
            out[t.task_id] = float(p)
    return out


def forecast_now(published: list[Task], upcoming: list[Task], features: dict[str, dict], penalty: float) -> dict[str, float]:
    """Fit on every result already published, then forecast quarters nobody has seen yet."""
    today = min(t.as_of for t in upcoming)
    train = [t for t in published if t.label is not None and t.reported_on < today]
    model = Logit(penalty).fit(_matrix(train, features), np.array([t.label for t in train], dtype=float))
    return {t.task_id: float(p) for t, p in zip(upcoming, model.predict(_matrix(upcoming, features)))}


def effects(tasks: list[Task], features: dict[str, dict], penalty: float, plan: Plan) -> list[dict]:
    """What a one-standard-deviation rise in each feature does to the forecast, in percentage
    points, holding the others fixed. Intervals are clustered by firm and quarter."""
    x = _matrix(tasks, features)
    y = np.array([t.label for t in tasks], dtype=float)
    m = Logit(penalty).fit(x, y)
    d = m._design(x)
    p = 1 / (1 + np.exp(-d @ m.beta))
    influence = (d * (y - p)[:, None]) @ np.linalg.inv(m.hessian)  # each task's pull on each weight
    slope = float(np.mean(p * (1 - p)))
    firms, quarters = [t.ticker for t in tasks], [quarter_of(t.period_end) for t in tasks]
    groups = [g for g in (firms, quarters) if len(set(g)) > 1]  # one quarter alone has no spread to measure
    crit = t_critical(min(len(set(g)) for g in groups) - 1)
    out = []
    for j, name in enumerate(plan.features, start=1):
        u = influence[:, j].tolist()
        v = [_cluster_variance(u, g) for g in groups]
        both = sum(v) - _cluster_variance(u, list(range(len(u)))) if len(v) == 2 else 0.0
        se = math.sqrt(max(both, *v))
        b = float(m.beta[j])
        out.append({"feature": name, "points": round(100 * slope * b, 1),
                    "ci95": [round(100 * slope * (b - crit * se), 1), round(100 * slope * (b + crit * se), 1)],
                    "expected_sign": plan.features[name][1], "missing": round(float(np.isnan(x[:, j - 1]).mean()), 3)})
    return out


def calibration(ps: list[float], ys: list[int], bins: int = 5) -> list[dict]:
    """When it says 70%, does it happen 70% of the time? Equal-sized groups, low to high."""
    pairs = sorted(zip(ps, ys))
    cuts = [round(i * len(pairs) / bins) for i in range(bins + 1)]
    return [{"n": b - a, "forecast": round(statistics.fmean(p for p, _ in pairs[a:b]), 3),
             "happened": round(statistics.fmean(y for _, y in pairs[a:b]), 3)}
            for a, b in zip(cuts, cuts[1:]) if b > a]


def report(tasks: list[Task], features: dict[str, dict], plan: Plan, today: date) -> tuple[dict, dict[str, float]]:
    """(results on quarters after DEV_END, every walk-forward forecast).

    The results hold averages only, never a firm's own figures, so they can be published
    even when the data behind them is licensed.
    """
    forecasts = walk_forward(tasks, features, PENALTY, date(2012, 12, 31), today)
    test = [t for t in tasks if t.period_end > DEV_END and t.task_id in forecasts and t.label is not None]
    ys = [t.label for t in test]
    clusters = {"firms": [t.ticker for t in test], "quarters": [quarter_of(t.period_end) for t in test]}

    def squared(preds: dict[str, float]) -> list[float]:
        return [(preds[t.task_id] - y) ** 2 for t, y in zip(test, ys)]
    rules = baselines(tasks)
    ours = squared(forecasts)
    scores = {"regression": metrics([forecasts[t.task_id] for t in test], ys)}
    versus = {}
    for name, preds in rules.items():
        theirs = squared(preds)
        scores[name] = metrics([preds[t.task_id] for t in test], ys)
        versus[name] = {"skill": round(1 - sum(ours) / sum(theirs), 3),
                        "brier_difference": mean_ci([a - b for a, b in zip(ours, theirs)], clusters)}

    years = sorted({t.period_end.year for t in test})
    rival = squared(rules[plan.rival])
    by_year = [{"year": year, "n": len(idx), "share_up": round(statistics.fmean(ys[i] for i in idx), 3),
                "regression": round(statistics.fmean(ours[i] for i in idx), 4),
                "rival": round(statistics.fmean(rival[i] for i in idx), 4)}
               for year in years for idx in [[i for i, t in enumerate(test) if t.period_end.year == year]]]

    # How much worse is the forecast if one feature is taken away?
    without = {}
    for name in plan.features:
        blank = {k: {**v, name: None} for k, v in features.items()}
        preds = walk_forward(tasks, blank, PENALTY, DEV_END, today)
        without[name] = round(brier([preds[t.task_id] for t in test], ys) - scores["regression"]["brier"], 4)
    return {"test_period": f"quarters ending after {DEV_END}", "tasks": len(test),
            "quarters": len(set(clusters["quarters"])), "share_up": round(statistics.fmean(ys), 3),
            "rival": plan.rival, "scores": scores, "regression_versus": versus, "by_year": by_year,
            "calibration": calibration([forecasts[t.task_id] for t in test], ys),
            "effects": effects([t for t in tasks if t.label is not None], features, PENALTY, plan),
            "brier_increase_without": without}, forecasts
