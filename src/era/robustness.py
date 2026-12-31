"""Do the conclusions hang on a few quarters, on the pilot, or on which cases got finished?

Each check recomputes a headline estimate on a different slice of the same forecasts. None of
them is a new test: they show how far the published numbers could have moved.
"""
from __future__ import annotations

import statistics
from collections import Counter

from .link import information_added
from .stats import clusters_of, mean_ci
from .tasks import Task, quarter_of


def _finished(*arms: list[dict]) -> list[str]:
    """Tasks answered in every arm, in a fixed order."""
    ok = [{r["task_id"] for r in a if r["label"] is not None and all(x["p"] is not None for x in r["rounds"])}
          for a in arms]
    return sorted(set.intersection(*ok))


def _final_errors(rows: list[dict]) -> dict[str, float]:
    return {r["task_id"]: (r["p"] - r["label"]) ** 2 for r in rows if r["label"] is not None and r["p"] is not None}


def slices(effect: dict[str, float], rows: dict[str, dict], pilot: set[str], estimate) -> dict:
    """One estimate for everything, each quarter alone, without each quarter, and by pilot."""
    ids = sorted(effect)
    quarters = sorted({rows[i]["quarter"] for i in ids})

    def on(keep) -> dict:
        chosen = [i for i in ids if keep(i)]
        return estimate(chosen) if len(chosen) >= 2 else {"n": len(chosen)}
    out = {"all": on(lambda i: True),
           "by_quarter": [{"quarter": q, "n": sum(rows[i]["quarter"] == q for i in ids),
                           "mean": round(statistics.fmean(effect[i] for i in ids if rows[i]["quarter"] == q), 4)}
                          for q in quarters],
           "leaving_out": [{"quarter": q, **on(lambda i, q=q: rows[i]["quarter"] != q)} for q in quarters]}
    if pilot & set(ids):
        out |= {"pilot_only": on(lambda i: i in pilot), "without_pilot": on(lambda i: i not in pilot)}
    return out


def debate(rows: dict[str, list[dict]], pilot: set[str]) -> dict:
    """Debate minus second look (negative = debate better), for the two planned questions."""
    ids = _finished(*rows.values())
    error = {arm: _final_errors(r) for arm, r in rows.items()}
    info = {r["task_id"]: r for r in rows["diverse-debate"]}
    different = {i: error["diverse-debate"][i] - error["diverse-reflect"][i] for i in ids}
    copies = {i: error["same-debate"][i] - error["same-reflect"][i] for i in ids}
    extra = {i: different[i] - copies[i] for i in ids}

    def mean_of(effect):
        return lambda chosen: mean_ci([effect[i] for i in chosen], clusters_of([info[i] for i in chosen]))
    return {"different_models": slices(different, info, pilot, mean_of(different)),
            "extra_benefit_of_being_different": slices(extra, info, pilot, mean_of(extra))}


def reading(rows: dict[str, list[dict]], tasks: list[Task], tough: dict[str, float]) -> dict:
    """The two planned questions of the reading test, leaving out one quarter at a time."""
    found = {v: {r["task_id"]: r for r in rs if r["p"] is not None} for v, rs in rows.items()}
    by_id = {t.task_id: t for t in tasks if t.label is not None and t.task_id in tough}
    ids = sorted(set.intersection(*(set(f) for f in found.values())) & set(by_id))
    info = found["words"]
    better = {i: (found["everything"][i]["p"] - by_id[i].label) ** 2 - (found["numbers"][i]["p"] - by_id[i].label) ** 2
              for i in ids}

    def words(chosen):
        return {"n": len(chosen), **information_added([by_id[i] for i in chosen], [tough[i] for i in chosen],
                                                      [found["words"][i]["p"] for i in chosen])}
    q1 = slices(better, info, set(), words)
    del q1["by_quarter"]  # a regression on 40 firms in one quarter would mean nothing
    return {"words_alone_add": q1,
            "filings_improve_forecasts": slices(better, info, set(), lambda c: mean_ci(
                [better[i] for i in c], clusters_of([info[i] for i in c])))}


def missing_cases(eligible: list[Task], first_finished: set[str], tough: dict[str, float]) -> dict:
    """Were the cases left out of the first published result (399 of them) different?"""
    groups = {"included": [t for t in eligible if t.task_id in first_finished],
              "left_out": [t for t in eligible if t.task_id not in first_finished]}

    def describe(ts: list[Task]) -> dict:
        known = [t for t in ts if t.label is not None and t.task_id in tough]
        return {"n": len(ts)} | ({"share_up": round(statistics.fmean(t.label for t in known), 3),
                                  "regression_brier": round(statistics.fmean(
                                      (tough[t.task_id] - t.label) ** 2 for t in known), 4)} if known else {})

    def table(key) -> list[dict]:
        a, b = (Counter(key(t) for t in groups[g]) for g in ("included", "left_out"))
        return [{"key": k, "included": a[k], "left_out": b[k], "share_left_out": round(b[k] / (a[k] + b[k]), 3)}
                for k in sorted(set(a) | set(b))]
    firms = [r for r in table(lambda t: t.ticker) if r["left_out"]]
    return {"included": describe(groups["included"]), "left_out": describe(groups["left_out"]),
            "by_quarter": table(lambda t: quarter_of(t.period_end)),
            "firms_with_cases_left_out": sorted(firms, key=lambda r: (-r["left_out"], r["key"]))}
