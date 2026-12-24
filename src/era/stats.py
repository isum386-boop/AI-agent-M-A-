"""Averages with honest error bars.

Tasks are not independent draws. In a bad quarter most firms miss together, and one firm's
quarters resemble each other. Treating 300 tasks as 300 independent facts makes intervals far
too narrow, so standard errors here are clustered two ways, by firm and by calendar quarter
(Cameron, Gelbach & Miller 2011): V = V_firm + V_quarter - V_task.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

Z = 1.959964
FEW_QUARTERS = 8


def t_critical(df: int) -> float:
    """97.5% point of Student's t (Cornish-Fisher expansion; exact values for tiny df)."""
    exact = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
    if df in exact:
        return exact[df]
    z, v = Z, df
    return (z + (z**3 + z) / (4 * v) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * v**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * v**3))


def clusters_of(rows: list[dict]) -> dict[str, list]:
    return {"firms": [r.get("ticker", r["task_id"]) for r in rows],
            "quarters": [r.get("quarter", r["task_id"]) for r in rows]}


def _cluster_variance(u: list[float], groups: list) -> float:
    sums: dict = defaultdict(float)
    for x, g in zip(u, groups):
        sums[g] += x
    k = len(sums)
    return sum(s * s for s in sums.values()) * k / (k - 1)


def mean_ci(xs: list[float], clusters: dict[str, list] | None = None, digits: int = 4) -> dict:
    """Mean, 95% interval, and the smallest true effect this sample would usually detect.

    An interval containing 0 means the effect can't be told apart from noise. If
    `detectable` is bigger than any effect you'd believe, the sample is too small: an
    interval containing 0 then says nothing either way.
    """
    n, mean = len(xs), statistics.fmean(xs)
    out: dict = {"mean": round(mean, digits), "n": n}
    if n < 2:
        return {**out, "ci95": None}
    u = [(x - mean) / n for x in xs]
    v_task = _cluster_variance(u, list(range(n)))
    v, df, v_one_way = -v_task, n - 1, []
    counts = {name: len(set(g)) for name, g in (clusters or {}).items()}
    usable = [name for name, k in counts.items() if 2 <= k < n]
    for name in usable:
        v_one_way.append(_cluster_variance(u, clusters[name]))
        df = min(df, counts[name] - 1)
    if len(usable) == 2:
        v = max(sum(v_one_way) - v_task, *v_one_way)  # never narrower than one-way
    else:
        v = v_one_way[0] if usable else v_task
    se, crit = math.sqrt(max(v, 0.0)), t_critical(df)
    out |= {"ci95": [round(mean - crit * se, digits), round(mean + crit * se, digits)],
            "detectable": round((crit + 0.84) * se, digits), **counts}
    q = counts.get("quarters")
    if q == 1:
        out["warning"] = "one quarter only: the interval can't include quarter-to-quarter shocks"
    elif q is not None and q < min(FEW_QUARTERS, n):
        out["warning"] = f"only {q} quarters: treat the interval as rough"
    return out
