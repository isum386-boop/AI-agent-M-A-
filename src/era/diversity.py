"""Do models from different labs make different mistakes, and do different pairs
gain more from working together?

Two analyses:
  error_correlations(rows)  From one run's round-0 answers (each model alone): do
                            pairs share blind spots, once the outcome is accounted
                            for? Averaging only cancels errors that are not shared.
  pair_report(...)          From pairwise debate runs: does working together help
                            some pairs more than others?

Both group models by `origin` (lab location), `weights` (open vs closed) and `lab` from
models.toml. These labels describe the models; they don't establish what causes a gap.
`design_summary` checks a line-up BEFORE you spend money: is it balanced, and can the
labels be told apart?
"""
from __future__ import annotations

import itertools
import statistics
from collections import defaultdict

from .config import ModelSpec
from .scoring import _sq
from .stats import clusters_of, mean_ci

GROUP_ATTRS = ("origin", "weights", "lab")


def round0_members(row: dict) -> list[dict]:
    return row["rounds"][0]["members"] if "rounds" in row else row["members"]


def _labels(members: list[dict]) -> list[str]:
    keys = [m["model_key"] for m in members]
    return [k if keys.count(k) == 1 else f"{k}#{m['sample_idx']}" for k, m in zip(keys, members)]


def _model_of(label: str) -> str:
    return label.split("#")[0]


def forecast_table(rows: list[dict]) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """label -> {task_id: probability}, plus task_id -> outcome. Unresolved tasks are left out."""
    probs: dict[str, dict[str, float]] = defaultdict(dict)
    outcomes = {}
    for r in rows:
        if r["label"] is None:
            continue
        outcomes[r["task_id"]] = r["label"]
        ms = round0_members(r)
        for lab, m in zip(_labels(ms), ms):
            if m["parse_ok"]:
                probs[lab][r["task_id"]] = m["probability"]
    return dict(probs), outcomes


def corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sxx * syy) ** 0.5


def _r(x: float | None, k: int = 3) -> float | None:
    return None if x is None else round(x, k)


def _attr(models: dict[str, ModelSpec], label: str, attr: str) -> str:
    spec = models.get(_model_of(label))
    return getattr(spec, attr, "") if spec else ""


def _demean(ps: list[float], ys: list[int]) -> list[float]:
    """Subtract the model's average forecast among tasks with the same outcome."""
    out = list(ps)
    for c in (0, 1):
        idx = [i for i, y in enumerate(ys) if y == c]
        if idx:
            m = statistics.fmean(ps[i] for i in idx)
            for i in idx:
                out[i] = ps[i] - m
    return out


def shared_error_corr(pa: list[float], pb: list[float], ys: list[int]) -> float | None:
    """Correlation of two models' forecasts AFTER removing what the outcome explains.

    Raw error correlation (p - y) is misleading: every model's error contains the same
    -y term, so even two models guessing independently at random look ~0.9 correlated.
    Instead, demean each model's forecasts within the y=1 tasks and within the y=0 tasks,
    then correlate. This asks: on tasks with the same outcome, do they lean the same way?
    """
    return corr(_demean(pa, ys), _demean(pb, ys))


def _corr_contributions(pa: list[float], pb: list[float], ys: list[int]) -> list[float] | None:
    """One value per task whose average is the shared error correlation, so the correlation
    gets the same clustered interval as any other average (its influence function)."""
    a, b = _demean(pa, ys), _demean(pb, ys)
    r = corr(a, b)
    if r is None:
        return None
    sa, sb = statistics.pstdev(a), statistics.pstdev(b)
    za, zb = [x / sa for x in a], [x / sb for x in b]
    return [x * y - r / 2 * (x * x + y * y) + r for x, y in zip(za, zb)]


def _pair_stats(pa: dict[str, float], pb: dict[str, float], y: dict[str, int],
                rows: dict[str, dict]) -> dict | None:
    ids = sorted(pa.keys() & pb.keys())
    if len(ids) < 3:
        return None
    fa, fb, ys = [pa[i] for i in ids], [pb[i] for i in ids], [y[i] for i in ids]
    wa = [(p > 0.5) != bool(o) for p, o in zip(fa, ys)]
    wb = [(p > 0.5) != bool(o) for p, o in zip(fb, ys)]
    parts = _corr_contributions(fa, fb, ys)
    est = mean_ci(parts, clusters_of([rows[i] for i in ids]), 3) if parts else {}
    return {
        "n": len(ids),
        "shared_error_corr": est.get("mean"),
        "shared_error_corr_ci95": est.get("ci95"),
        "raw_error_corr": _r(corr([p - o for p, o in zip(fa, ys)], [p - o for p, o in zip(fb, ys)])),
        "both_wrong": _r(statistics.fmean(a and b for a, b in zip(wa, wb))),
        "both_wrong_if_independent": _r(statistics.fmean(wa) * statistics.fmean(wb)),
    }


def _same_pattern(names: list[str], models: dict[str, ModelSpec], attr: str) -> list[bool] | None:
    """For each pair of models: same group? None if the label can't split the line-up."""
    v = [_attr(models, n, attr) for n in names]
    if not all(v) or len(set(v)) < 2:
        return None
    return [v[i] == v[j] for i, j in itertools.combinations(range(len(names)), 2)]


def collinearity_warning(names: list[str], models: dict[str, ModelSpec]) -> str | None:
    """Two labels that split the models into identical groups can't be told apart."""
    pats = {a: _same_pattern(names, models, a) for a in GROUP_ATTRS}
    pats = {a: p for a, p in pats.items() if p is not None and any(p)}  # skip all-unique labels
    clashes = [f"{a} and {b}" for a, b in itertools.combinations(pats, 2) if pats[a] == pats[b]]
    if not clashes:
        return None
    return (f"{'; '.join(clashes)} split these models into identical groups, so a gap between "
            "groups could come from either label; this line-up can't tell them apart.")


def design_summary(names: list[str], models: dict[str, ModelSpec]) -> dict:
    """Origin x weights grid, how each pair differs, and any problems, before any API calls."""
    origins = sorted({_attr(models, n, "origin") for n in names})
    weights = sorted({_attr(models, n, "weights") for n in names})
    grid = {o: {w: [n for n in names if _attr(models, n, "origin") == o
                    and _attr(models, n, "weights") == w] for w in weights} for o in origins}
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        same = [k for k in GROUP_ATTRS if _attr(models, a, k) and _attr(models, a, k) == _attr(models, b, k)]
        diff = [k for k in GROUP_ATTRS if k not in same]
        pairs[f"{a}+{b}"] = ("same " + ", ".join(same) if same else "nothing shared") + \
            ("; different " + ", ".join(diff) if diff else "")
    problems = []
    if "" in origins or "" in weights:
        problems.append("some models have no origin or weights in models.toml")
    empty = [f"{o}/{w}" for o in origins for w in weights if not grid[o][w]]
    if empty:
        problems.append(f"unbalanced: no model in {', '.join(empty)}")
    warn = collinearity_warning(names, models)
    if warn:
        problems.append(warn)
    dates = {n: models[n].released for n in names if n in models and models[n].released}
    if len(dates) > 1:
        old, new = min(dates, key=dates.get), max(dates, key=dates.get)
        months = round((dates[new] - dates[old]).days / 30.4)
        if months > 9:
            problems.append(f"{old} is {months} months older than {new}, so differences between "
                            "models may just be age")
    return {"grid": grid, "balanced": not empty and len(origins) > 1 and len(weights) > 1,
            "pairs": pairs, "problems": problems}


def _group_contrast(probs, y, rows, names, models, attr) -> dict | None:
    pairs = list(itertools.combinations(names, 2))
    tag = {n: _attr(models, n, attr) for n in names}
    if not all(tag.values()):
        return None
    within = [p for p in pairs if tag[p[0]] == tag[p[1]]]
    cross = [p for p in pairs if tag[p[0]] != tag[p[1]]]
    if not within or not cross:
        return None
    ids = sorted(set.intersection(*(set(probs[n]) for n in names)))
    if len(ids) < 3:
        return None
    ys = [y[i] for i in ids]

    def average(group):
        parts = [_corr_contributions([probs[a][i] for i in ids], [probs[b][i] for i in ids], ys)
                 for a, b in group]
        return None if None in parts else [statistics.fmean(col) for col in zip(*parts)]

    w, c = average(within), average(cross)
    if w is None or c is None:
        return None
    est = mean_ci([x - z for x, z in zip(w, c)], clusters_of([rows[i] for i in ids]), 3)
    return {"groups": {n: tag[n] for n in names},
            "within_pairs": ["|".join(p) for p in within],
            "cross_pairs": ["|".join(p) for p in cross],
            "n_tasks": len(ids),
            "within_minus_cross_shared_error_corr": est["mean"], "ci95": est["ci95"]}


def error_correlations(rows: list[dict], models: dict[str, ModelSpec]) -> dict:
    """Positive within_minus_cross = models in the same group share more of their mistakes."""
    probs, y = forecast_table(rows)
    by_id = {r["task_id"]: r for r in rows}
    names = sorted(probs)
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        st = _pair_stats(probs[a], probs[b], y, by_id)
        if st:
            pairs[f"{a}|{b}"] = st
    out: dict = {"how_to_read": (
        "shared_error_corr: on tasks with the same outcome, do the two models lean the same way? "
        "Near 1 = same blind spots, so averaging them gains little; near 0 = independent. "
        "raw_error_corr is shown for reference only: the shared outcome inflates it. "
        "within_minus_cross > 0 = models in the same group share more blind spots."), "pairs": pairs, "groups": {}}
    for attr in GROUP_ATTRS:
        g = _group_contrast(probs, y, by_id, names, models, attr)
        if g:
            out["groups"][attr] = g
    warn = collinearity_warning(names, models)
    if warn:
        out["warning"] = warn
    return out


def pair_report(rows_by_pair: dict[tuple[str, str], list[dict]],
                models: dict[str, ModelSpec]) -> dict:
    """Compare pairwise debates on the tasks every pair completed."""
    valid = {pair: {r["task_id"]: r for r in rows
                    if r["label"] is not None and all(x["p"] is not None for x in r["rounds"])}
             for pair, rows in rows_by_pair.items()}
    valid = {k: v for k, v in valid.items() if v}
    if not valid:
        return {"n_common_tasks": 0}
    ids = sorted(set.intersection(*(set(v) for v in valid.values())))
    if not ids:
        return {"n_common_tasks": 0}

    def delta(rows, i):  # squared error after debate minus before; negative = helped
        r = rows[i]
        return _sq(r["rounds"][-1]["p"], r["label"]) - _sq(r["rounds"][0]["p"], r["label"])

    clusters = clusters_of([next(iter(valid.values()))[i] for i in ids])
    table = []
    for (a, b), rows in valid.items():
        sub = [rows[i] for i in ids]
        probs, y = forecast_table(sub)
        st = _pair_stats(probs.get(a, {}), probs.get(b, {}), y, rows) or {}
        table.append({
            "pair": f"{a}+{b}",
            "brier_alone": round(statistics.fmean(_sq(r["rounds"][0]["p"], r["label"]) for r in sub), 4),
            "brier_together": round(statistics.fmean(_sq(r["rounds"][-1]["p"], r["label"]) for r in sub), 4),
            "effect_of_working_together": mean_ci([delta(rows, i) for i in ids], clusters),
            "round0_shared_error_corr": st.get("shared_error_corr"),
            **{f"same_{attr}": _attr(models, a, attr) == _attr(models, b, attr) != ""
               for attr in GROUP_ATTRS},
            "difference": design_summary([a, b], models)["pairs"][f"{a}+{b}"],
        })
    table.sort(key=lambda t: (t["round0_shared_error_corr"] is None,
                              t["round0_shared_error_corr"] or 0))

    summary = {}
    for attr in GROUP_ATTRS:
        same = [p for p in valid if _attr(models, p[0], attr) == _attr(models, p[1], attr) != ""]
        diff = [p for p in valid if p not in same and _attr(models, p[0], attr) and _attr(models, p[1], attr)]
        if same and diff:
            per_task = [statistics.fmean(delta(valid[p], i) for p in diff)
                        - statistics.fmean(delta(valid[p], i) for p in same) for i in ids]
            summary[attr] = {"same_group_pairs": ["+".join(p) for p in same],
                             "different_group_pairs": ["+".join(p) for p in diff],
                             "different_minus_same_effect": mean_ci(per_task, clusters)}
    names = sorted({m for p in valid for m in p})
    out = {"how_to_read": (
        "effect_of_working_together < 0 = debate lowered Brier (helped). "
        "different_minus_same_effect < 0 = pairs from different groups gained more from debate."),
        "n_common_tasks": len(ids), "pairs": table, "by_group": summary}
    warn = collinearity_warning(names, models)
    if warn:
        out["warning"] = warn
    return out
