"""Scoring: is the AI better than dumb baselines, and is the edge real or memorised?

Brier score = mean (p - outcome)^2. Lower is better. Always guessing 0.5 gives 0.25.
Skill = 1 - Brier / baseline Brier: above 0 beats the baseline, 1 is perfect.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict, deque

from .config import ModelSpec
from .stats import clusters_of, mean_ci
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


def _sq(p: float, y: int) -> float:
    return (p - y) ** 2


def _right(p: float, y: int) -> bool:
    return (p > 0.5) == bool(y)


# ---------------------------------------------------------------- baselines

def baselines(tasks: list[Task]) -> dict[str, dict[str, float]]:
    """Forecasts that need no AI, using only outcomes already reported at as_of.

    firm_base_rate    how often this firm's EPS has risen
    recent_base_rate  how often any firm's EPS rose, over the past year of reports
    persistence       how often EPS rises after a rise (or after a fall), learned from all firms
    """
    out: dict[str, dict[str, float]] = {
        "coin_flip": {}, "firm_base_rate": {}, "recent_base_rate": {}, "persistence": {}}
    reported = deque(sorted((t for t in tasks if t.label is not None), key=lambda t: t.reported_on))
    firm: dict[str, list[int]] = defaultdict(list)
    recent: deque[Task] = deque()
    after = {0: [1, 2], 1: [1, 2]}  # last outcome -> [rises, total], with one of each to start
    for t in sorted(tasks, key=lambda t: t.as_of):
        while reported and reported[0].reported_on < t.as_of:
            k = reported.popleft()
            if firm[k.ticker]:
                after[firm[k.ticker][-1]][0] += k.label
                after[firm[k.ticker][-1]][1] += 1
            firm[k.ticker].append(k.label)
            recent.append(k)
        while recent and (t.as_of - recent[0].reported_on).days > 365:
            recent.popleft()
        past = firm[t.ticker]
        out["coin_flip"][t.task_id] = 0.5
        out["firm_base_rate"][t.task_id] = (sum(past) + 1) / (len(past) + 2)
        out["recent_base_rate"][t.task_id] = (sum(k.label for k in recent) + 1) / (len(recent) + 2)
        ups, total = after[past[-1]] if past else (1, 2)
        out["persistence"][t.task_id] = ups / total
    return out


def _versus_baselines(rows: list[dict], base: dict[str, dict[str, float]]) -> dict:
    ys = [r["label"] for r in rows]
    ours = [_sq(r["p"], y) for r, y in zip(rows, ys)]
    out = {}
    for name, preds in base.items():
        ps = [preds[r["task_id"]] for r in rows]
        theirs = [_sq(p, y) for p, y in zip(ps, ys)]
        out[name] = {**metrics(ps, ys),
                     "skill": round(1 - sum(ours) / sum(theirs), 3) if sum(theirs) else None,
                     "brier_difference": mean_ci([a - b for a, b in zip(ours, theirs)], clusters_of(rows))}
    return out


# ---------------------------------------------------------------- scoring a run

def exposure(row: dict, spec: ModelSpec | None) -> str:
    """Could this model have seen the outcome in training?

    unseen   the quarter ended after the cutoff (or, if undocumented, after release)
    seen     the results were filed before the cutoff
    unclear  in between, or nothing documented
    """
    if spec is None:
        return "unclear"
    end = row.get("period_end") or row.get("as_of")
    if spec.clean_after and end and end > spec.clean_after.isoformat():
        return "unseen"
    if spec.training_cutoff and row["reported_on"] <= spec.training_cutoff.isoformat():
        return "seen"
    return "unclear"


def _alone(row: dict) -> list[dict]:
    """Each model's own view, before hearing anyone else's."""
    return row["rounds"][0]["members"] if "rounds" in row else row["members"]


def score(rows: list[dict], tasks: list[Task], models: dict[str, ModelSpec],
          regression: dict[str, float] | None = None) -> dict:
    waiting = sum(r["label"] is None for r in rows)
    rows = [r for r in rows if r["label"] is not None]
    valid = [r for r in rows if r["p"] is not None]
    if not valid:
        return {"n": 0, "waiting_for_results": waiting}
    base = baselines(tasks)
    if regression and all(r["task_id"] in regression for r in rows):
        base["regression"] = regression  # the toughest benchmark: see regression.py
    ys = [r["label"] for r in valid]
    calls = [m for r in rows for x in r.get("rounds", [r]) for m in x["members"]]
    report = {"setup": metrics([r["p"] for r in valid], ys),
              "waiting_for_results": waiting,
              "parse_failures": sum(not m["parse_ok"] for m in calls),
              "cut_off_answers": sum(m.get("finish_reason") == "length" for m in calls),
              "baselines": _versus_baselines(valid, base)}

    # The headline: only quarters no member could have seen in training.
    clean = [r for r in valid if all(exposure(r, models.get(m["model_key"])) == "unseen"
                                     for m in r["members"])]
    report["unseen_by_every_model"] = (
        {**metrics([r["p"] for r in clean], [r["label"] for r in clean]),
         "baselines": _versus_baselines(clean, base)} if clean else {"n": 0})

    # Memorisation: does a model's skill vanish on quarters it can't have seen? Skill, not
    # raw Brier, because some periods are simply easier to forecast than others.
    seen: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for m in _alone(r):
            if m["parse_ok"]:
                seen[m["model_key"]][exposure(r, models.get(m["model_key"]))].append(
                    {**r, "p": m["probability"]})
    report["leakage_test"] = {
        k: {b: {**metrics([r["p"] for r in rs], [r["label"] for r in rs]),
                "skill_vs_firm_base_rate": _versus_baselines(rs, base)["firm_base_rate"]["skill"]}
            for b, rs in d.items()} for k, d in seen.items()}
    if any(r.get("context") == "recall" for r in rows):
        report["recall_probe"] = score_recall(rows, models)

    if any(r["dispersion"] > 0 for r in valid) and len(valid) >= 9:
        srt = sorted(valid, key=lambda r: r["dispersion"])
        k = len(srt) // 3
        report["by_disagreement"] = {
            name: {**metrics([r["p"] for r in g], [r["label"] for r in g]),
                   "mean_dispersion": round(statistics.fmean(r["dispersion"] for r in g), 4)}
            for name, g in (("low", srt[:k]), ("mid", srt[k:2 * k]), ("high", srt[2 * k:]))}
    if any("rounds" in r for r in rows):
        report["rounds"] = score_debate([r for r in rows if "rounds" in r])
    return report


def score_recall(rows: list[dict], models: dict[str, ModelSpec]) -> dict:
    """Closed-book: how often does a model state the actual EPS from memory?

    Any task it can recall is contaminated for that model, whatever its documented cutoff.
    """
    out: dict = {}
    for key in sorted({m["model_key"] for r in rows for m in r["members"]}):
        groups: dict[str, list[bool]] = defaultdict(list)
        hits = []
        for r in rows:
            for m in r["members"]:
                if m["model_key"] != key or not m["parse_ok"]:
                    continue
                said = m.get("recalled_eps")
                hit = said is not None and abs(said - r["target_eps"]) <= max(0.01, 0.01 * abs(r["target_eps"])) + 1e-9
                groups[exposure(r, models.get(key))].append(hit)
                if hit:
                    hits.append(r["task_id"])
        out[key] = {"recalled_exactly": {g: {"n": len(h), "share": round(sum(h) / len(h), 3)}
                                         for g, h in groups.items()},
                    "contaminated_tasks": sorted(set(hits))}
    return out


def score_debate(rows: list[dict]) -> dict:
    """Did the extra rounds help, and HOW did the group change its mind?"""
    rows = [r for r in rows if r["label"] is not None and all(rd["p"] is not None for rd in r["rounds"])]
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
    # per task: squared error after the last round minus before. Negative = it helped.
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
        for m0, mf in zip(r["rounds"][0]["members"], r["rounds"][-1]["members"]):
            if m0["parse_ok"] and mf["parse_ok"]:
                d = rev[m0["model_key"]]
                d["abs_revision"].append(abs(mf["probability"] - m0["probability"]))
                d["error_reduction"].append(abs(m0["probability"] - y) - abs(mf["probability"] - y))
    by_model = {k: {"n": len(v["abs_revision"]),
                    "mean_abs_revision": round(statistics.fmean(v["abs_revision"]), 4),
                    "mean_error_reduction": round(statistics.fmean(v["error_reduction"]), 4)}
                for k, v in rev.items()}

    return {"n": len(rows), "protocol": rows[0].get("protocol", "debate"), "per_round": per_round,
            "brier_change_final_minus_round0": mean_ci(delta, clusters_of(rows)),
            "flips": flips,
            "herding": {"tasks_where_confident_member_was_not_most_accurate": conflict,
                        "group_moved_toward_most_confident": toward_conf,
                        "group_moved_toward_most_accurate": toward_acc},
            "by_model": by_model}


# ---------------------------------------------------------------- the 2x2

def two_by_two(same_rows: list[dict], diverse_rows: list[dict],
               same_reflect: list[dict] | None = None,
               diverse_reflect: list[dict] | None = None) -> dict:
    """{alone, together} x {same model, different models}, on the tasks every run shares.

    Brier is lower-is-better, so a negative effect means "helped" and a negative interaction
    means working together helps more when the models are different.

    With the reflect (placebo) runs, "hearing from colleagues" = debate minus reflect.
    Without them, "together minus alone" mixes that with simply getting a second look.
    """
    runs = {"same": same_rows, "diverse": diverse_rows}
    if same_reflect and diverse_reflect:
        runs |= {"same_reflect": same_reflect, "diverse_reflect": diverse_reflect}
    by_id = {k: {r["task_id"]: r for r in rows if r["label"] is not None
                 and all(x["p"] is not None for x in r["rounds"])} for k, rows in runs.items()}
    ids = sorted(set.intersection(*(set(v) for v in by_id.values())))
    if not ids:
        return {"n_tasks": 0}
    clusters = clusters_of([by_id["same"][i] for i in ids])

    def se(run: str, k: int) -> list[float]:
        return [_sq(by_id[run][i]["rounds"][k]["p"], by_id[run][i]["label"]) for i in ids]

    def minus(a: list[float], b: list[float]) -> list[float]:
        return [x - y for x, y in zip(a, b)]

    def effect(xs: list[float]) -> dict:
        return mean_ci(xs, clusters)

    cells = {"same_alone": se("same", 0), "same_together": se("same", -1),
             "diverse_alone": se("diverse", 0), "diverse_together": se("diverse", -1)}
    collab_same = minus(cells["same_together"], cells["same_alone"])
    collab_div = minus(cells["diverse_together"], cells["diverse_alone"])
    out = {"n_tasks": len(ids),
           "effect_of_working_together_same_model": effect(collab_same),
           "effect_of_working_together_diverse_models": effect(collab_div),
           "effect_of_diversity_alone": effect(minus(cells["diverse_alone"], cells["same_alone"])),
           "interaction_diversity_x_together": effect(minus(collab_div, collab_same))}
    if "same_reflect" in runs:
        cells |= {"same_reflect": se("same_reflect", -1), "diverse_reflect": se("diverse_reflect", -1)}
        peers_same = minus(cells["same_together"], cells["same_reflect"])
        peers_div = minus(cells["diverse_together"], cells["diverse_reflect"])
        out |= {"effect_of_hearing_colleagues_same_model": effect(peers_same),
                "effect_of_hearing_colleagues_diverse_models": effect(peers_div),
                "interaction_diversity_x_colleagues": effect(minus(peers_div, peers_same))}
    else:
        out["warning"] = ("no reflect runs given, so 'working together' also includes the gain "
                          "from simply taking a second look")
    return {"n_tasks": len(ids), "brier": {k: round(statistics.fmean(v), 4) for k, v in cells.items()}, **out}
