"""A logistic regression that forecasts EPS direction: the no-AI benchmark.

P(EPS up) = logistic(intercept + sum of weight x standardised feature)

Tested walk-forward: to forecast a quarter, fit only on results already published before
that quarter's first forecast date, then move on. A small ridge penalty shrinks the weights,
because early on there are few quarters to learn from.

The plan was fixed, and committed, before looking at any result after 2017:
  features and penalty   chosen on quarters up to 2017 only
  test                   every quarter from 2018, run once
  main question          is its Brier score lower than the persistence rule's?
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from datetime import date

import numpy as np

from .features import FEATURES, FeatureBuilder
from .scoring import baselines, brier, metrics
from .stats import _cluster_variance, mean_ci, t_critical
from .tasks import Task, quarter_of

DEV_END = date(2017, 12, 31)   # every modelling choice was made on quarters up to here
PENALTY = 3.0                  # Brier was flat from 0.1 to 10 there (0.2162 to 0.2167)
MIN_TRAINING_TASKS = 200
NAMES = list(FEATURES)


def _matrix(rows: list[dict[str, float | None]]) -> np.ndarray:
    return np.array([[np.nan if r[n] is None else r[n] for n in NAMES] for r in rows], dtype=float)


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
        model = Logit(penalty).fit(_matrix([features[t.task_id] for t in train]),
                                   np.array([t.label for t in train], dtype=float))
        for t, p in zip(group, model.predict(_matrix([features[t.task_id] for t in group]))):
            out[t.task_id] = float(p)
    return out


def effects(tasks: list[Task], features: dict[str, dict], penalty: float) -> list[dict]:
    """What a one-standard-deviation rise in each feature does to P(EPS up), in percentage
    points, holding the others fixed. Intervals are clustered by firm and quarter."""
    x = _matrix([features[t.task_id] for t in tasks])
    y = np.array([t.label for t in tasks], dtype=float)
    m = Logit(penalty).fit(x, y)
    d = m._design(x)
    p = 1 / (1 + np.exp(-d @ m.beta))
    influence = (d * (y - p)[:, None]) @ np.linalg.inv(m.hessian)  # each task's pull on each weight
    slope = float(np.mean(p * (1 - p)))
    firms, quarters = [t.ticker for t in tasks], [quarter_of(t.period_end) for t in tasks]
    crit = t_critical(min(len(set(firms)), len(set(quarters))) - 1)
    out = []
    for j, name in enumerate(NAMES, start=1):
        u = influence[:, j].tolist()
        v_f, v_q = _cluster_variance(u, firms), _cluster_variance(u, quarters)
        se = math.sqrt(max(v_f + v_q - _cluster_variance(u, list(range(len(u)))), v_f, v_q))
        b = float(m.beta[j])
        out.append({"feature": name, "points": round(100 * slope * b, 1),
                    "ci95": [round(100 * slope * (b - crit * se), 1), round(100 * slope * (b + crit * se), 1)],
                    "expected_sign": FEATURES[name][1], "missing": round(float(np.isnan(x[:, j - 1]).mean()), 3)})
    return out


def calibration(ps: list[float], ys: list[int], bins: int = 5) -> list[dict]:
    """When it says 70%, does it happen 70% of the time? Equal-sized groups, low to high."""
    pairs = sorted(zip(ps, ys))
    cuts = [round(i * len(pairs) / bins) for i in range(bins + 1)]
    return [{"n": b - a, "forecast": round(statistics.fmean(p for p, _ in pairs[a:b]), 3),
             "happened": round(statistics.fmean(y for _, y in pairs[a:b]), 3)}
            for a, b in zip(cuts, cuts[1:]) if b > a]


def report(tasks: list[Task], facts: dict[str, dict], histories: dict, today: date) -> tuple[dict, dict[str, float]]:
    """(results on quarters after DEV_END, every walk-forward forecast)."""
    features_of = FeatureBuilder(facts, histories)
    features = {t.task_id: features_of.build(t) for t in tasks}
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
    persistence = squared(rules["persistence"])
    by_year = [{"year": year, "n": len(idx), "share_up": round(statistics.fmean(ys[i] for i in idx), 3),
                "regression": round(statistics.fmean(ours[i] for i in idx), 4),
                "persistence": round(statistics.fmean(persistence[i] for i in idx), 4)}
               for year in years for idx in [[i for i, t in enumerate(test) if t.period_end.year == year]]]

    # How much worse is the forecast if one feature is taken away?
    without = {}
    for name in NAMES:
        blank = {k: {**v, name: None} for k, v in features.items()}
        preds = walk_forward(tasks, blank, PENALTY, DEV_END, today)
        without[name] = round(brier([preds[t.task_id] for t in test], ys) - scores["regression"]["brier"], 4)
    return {"test_period": f"quarters ending after {DEV_END}", "tasks": len(test),
            "quarters": len(set(clusters["quarters"])), "share_up": round(statistics.fmean(ys), 3),
            "scores": scores, "regression_versus": versus, "by_year": by_year,
            "calibration": calibration([forecasts[t.task_id] for t in test], ys),
            "effects": effects([t for t in tasks if t.label is not None], features, PENALTY),
            "brier_increase_without": without}, forecasts
