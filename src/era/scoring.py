"""Scoring: is the AI better than dumb baselines, and is the edge real or memorised?

Brier score = mean (p - outcome)^2. Lower is better. Always guessing 0.5 gives 0.25.
"""
from __future__ import annotations

import math
import random
import statistics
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
        # debate rows: use round 0, the model's own view before seeing anyone else's
        members = r["rounds"][0]["members"] if "rounds" in r else r["members"]
        for m in members:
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
    if any("rounds" in r for r in rows):
        report["debate"] = score_debate([r for r in rows if "rounds" in r])
    return report


def bootstrap_mean_ci(xs: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean with a 95% bootstrap interval. If the interval spans 0, the effect isn't distinguishable from noise."""
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n_boot))
    return {"mean": round(statistics.fmean(xs), 5),
            "ci95": [round(means[int(0.025 * n_boot)], 5), round(means[int(0.975 * n_boot) - 1], 5)]}


def _sq(p: float, y: int) -> float:
    return (p - y) ** 2


def _right(p: float, y: int) -> bool:
    return (p > 0.5) == bool(y)


def score_debate(rows: list[dict]) -> dict:
    """Did working together help, and HOW did the group change its mind?"""
    rows = [r for r in rows if all(rd["p"] is not None for rd in r["rounds"])]
    if not rows:
        return {"n": 0}
    ys = [r["label"] for r in rows]
    per_round = []
    for k in range(len(rows[0]["rounds"])):
        ps = [r["rounds"][k]["p"] for r in rows]
        per_round.append({"round": k, **metrics(ps, ys), "mean_dispersion": round(
            statistics.fmean(r["rounds"][k]["dispersion"] for r in rows), 4)})

    p0 = [r["rounds"][0]["p"] for r in rows]
    pf = [r["rounds"][-1]["p"] for r in rows]
    # per task: squared error after debate minus before. Negative = debate helped.
    delta = [_sq(a, y) - _sq(b, y) for a, b, y in zip(pf, p0, ys)]

    flips = {"wrong_to_right": sum(not _right(b, y) and _right(a, y) for a, b, y in zip(pf, p0, ys)),
             "right_to_wrong": sum(_right(b, y) and not _right(a, y) for a, b, y in zip(pf, p0, ys))}

    # Herding test: on tasks where the most CONFIDENT member at round 0 was not the most
    # ACCURATE one, which of them did the group move toward?
    conflict = toward_conf = toward_acc = 0
    for r, y, a, b in zip(rows, ys, pf, p0):
        m0 = [m["probability"] for m in r["rounds"][0]["members"] if m["parse_ok"]]
        if len(m0) < 2:
            continue
        conf = max(m0, key=lambda p: abs(p - 0.5))
        acc = min(m0, key=lambda p: abs(p - y))
        if conf == acc:
            continue
        conflict += 1
        toward_conf += abs(a - conf) < abs(b - conf)
        toward_acc += abs(a - acc) < abs(b - acc)

    # Who changes their mind, and does changing it help? (per model)
    rev = defaultdict(lambda: {"abs_revision": [], "error_reduction": []})
    for r, y in zip(rows, ys):
        first, last = r["rounds"][0]["members"], r["rounds"][-1]["members"]
        for m0, mf in zip(first, last):
            if m0["parse_ok"] and mf["parse_ok"]:
                d = rev[m0["model_key"]]
                d["abs_revision"].append(abs(mf["probability"] - m0["probability"]))
                d["error_reduction"].append(abs(m0["probability"] - y) - abs(mf["probability"] - y))
    by_model = {k: {"n": len(v["abs_revision"]),
                    "mean_abs_revision": round(statistics.fmean(v["abs_revision"]), 4),
                    "mean_error_reduction": round(statistics.fmean(v["error_reduction"]), 4)}
                for k, v in rev.items()}

    return {"n": len(rows), "per_round": per_round,
            "brier_change_final_minus_round0": bootstrap_mean_ci(delta),
            "flips": flips,
            "herding": {"tasks_where_confident_member_was_not_most_accurate": conflict,
                        "group_moved_toward_most_confident": toward_conf,
                        "group_moved_toward_most_accurate": toward_acc},
            "by_model": by_model}


def two_by_two(same_rows: list[dict], diverse_rows: list[dict]) -> dict:
    """{alone, together} x {same model, different models}, on the tasks both runs share.

    The interaction asks: does working together help MORE when the models are different?
    Negative interaction = yes (Brier is lower-is-better).
    """
    same = {r["task_id"]: r for r in same_rows if all(x["p"] is not None for x in r["rounds"])}
    div = {r["task_id"]: r for r in diverse_rows if all(x["p"] is not None for x in r["rounds"])}
    ids = sorted(same.keys() & div.keys())
    if not ids:
        return {"n": 0}

    def se(r, k):
        return _sq(r["rounds"][k]["p"], r["label"])

    cells = {name: round(statistics.fmean(se(src[i], k) for i in ids), 4)
             for name, src, k in [("same_alone", same, 0), ("same_together", same, -1),
                                  ("diverse_alone", div, 0), ("diverse_together", div, -1)]}
    collab_same = [se(same[i], -1) - se(same[i], 0) for i in ids]
    collab_div = [se(div[i], -1) - se(div[i], 0) for i in ids]
    return {"n_tasks": len(ids), "brier": cells,
            "effect_of_working_together_same_model": bootstrap_mean_ci(collab_same),
            "effect_of_working_together_diverse_models": bootstrap_mean_ci(collab_div),
            "effect_of_diversity_alone": bootstrap_mean_ci(
                [se(div[i], 0) - se(same[i], 0) for i in ids]),
            "interaction_diversity_x_together": bootstrap_mean_ci(
                [d - s for d, s in zip(collab_div, collab_same)])}
