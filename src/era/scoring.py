"""Scoring: is the AI better than dumb baselines, and is the edge real or memorised?

Brier score = mean (p - outcome)^2. Lower is better. Always guessing 0.5 gives 0.25.
"""
from __future__ import annotations

import math
from collections import defaultdict

from .config import ModelSpec
from .tasks import Task


def brier(ps: list[float], ys: list[int]) -> float:
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)


def log_loss(ps: list[float], ys: list[int]) -> float:
    e = 1e-6
    return -sum(y * math.log(max(p, e)) + (1 - y) * math.log(max(1 - p, e))
                for p, y in zip(ps, ys)) / len(ps)


def accuracy(ps: list[float], ys: list[int]) -> float:
    return sum((p > 0.5) == bool(y) for p, y in zip(ps, ys)) / len(ps)


def metrics(ps, ys) -> dict:
    if not ps:
        return {"n": 0}
    return {"n": len(ps), "brier": round(brier(ps, ys), 4),
            "log_loss": round(log_loss(ps, ys), 4), "accuracy": round(accuracy(ps, ys), 3)}


def baselines(tasks: list[Task]) -> dict[str, dict[str, float]]:
    """Baselines may only use outcomes already reported at as_of (same rule as the agents)."""
    by_ticker = defaultdict(list)
    for t in tasks:
        by_ticker[t.ticker].append(t)
    out = {"coin_flip": {}, "firm_base_rate": {}, "last_outcome": {}}
    for t in tasks:
        known = sorted((k for k in by_ticker[t.ticker] if k.reported_on < t.as_of),
                       key=lambda k: k.reported_on)
        out["coin_flip"][t.task_id] = 0.5
        out["firm_base_rate"][t.task_id] = (
            (sum(k.label for k in known) + 1) / (len(known) + 2))  # Laplace smoothing
        out["last_outcome"][t.task_id] = (0.7 if known[-1].label else 0.3) if known else 0.5
    return out


def score(rows: list[dict], tasks: list[Task], models: dict[str, ModelSpec]) -> dict:
    valid = [r for r in rows if r["p"] is not None]
    ys = [r["label"] for r in valid]
    report = {"setup": metrics([r["p"] for r in valid], ys),
              "parse_failures": sum(not m["parse_ok"] for r in rows for m in r["members"]),
              "baselines": {}}
    base = baselines(tasks)
    for name, preds in base.items():
        report["baselines"][name] = metrics([preds[r["task_id"]] for r in valid], ys)

    # Leakage test: each member model, split by whether the outcome was reported
    # before or after that model's training cutoff.
    per_model = defaultdict(lambda: {"pre": ([], []), "post": ([], []), "unknown": ([], [])})
    for r in rows:
        for m in r["members"]:
            if not m["parse_ok"]:
                continue
            cutoff = models[m["model_key"]].training_cutoff if m["model_key"] in models else None
            bucket = ("unknown" if cutoff is None else
                      "pre" if r["reported_on"] <= cutoff.isoformat() else "post")
            per_model[m["model_key"]][bucket][0].append(m["probability"])
            per_model[m["model_key"]][bucket][1].append(r["label"])
    report["leakage_test"] = {k: {b: metrics(*v) for b, v in d.items() if v[0]}
                              for k, d in per_model.items()}

    # Disagreement test: are forecasts worse when members disagree?
    if any(r["dispersion"] > 0 for r in valid) and len(valid) >= 9:
        srt = sorted(valid, key=lambda r: r["dispersion"])
        k = len(srt) // 3
        terciles = {"low": srt[:k], "mid": srt[k:2 * k], "high": srt[2 * k:]}
        report["by_disagreement"] = {
            name: {**metrics([r["p"] for r in g], [r["label"] for r in g]),
                   "mean_dispersion": round(sum(r["dispersion"] for r in g) / len(g), 4)}
            for name, g in terciles.items()}
    return report
