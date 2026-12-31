"""Is the AI reading the filings, or just doing arithmetic?

One model answers the same question about the same firms from three versions of the evidence:

  numbers     past EPS and the figure to beat, no filings
  words       the filings with every digit and table removed, and no EPS figures at all
  everything  both, as in the other experiments

Fixed before the test was run:
  Question 1 (main)  Do words alone tell us something the numbers don't?  Yes if, holding the
                     tougher regression's forecast fixed, a higher words-only forecast means a
                     higher chance of success, with the whole 95% interval above zero.
  Question 2         Do the filings make the forecasts better?  Yes if "everything" has a lower
                     Brier score than "numbers", with the whole interval below zero.

Question 1 is the main one because "words" shares no figures with the regression, so a yes can't
come from arithmetic. In rehearsals on invented data with this many tasks, both questions found a
model that reads in at least 19 of 20 tries, and wrongly said yes in at most 1 of 40.
"""
from __future__ import annotations

import json
import statistics
from datetime import date
from pathlib import Path

from .agents import VIEWS
from .experiment import estimate_cost, run
from .link import information_added, ranking
from .scoring import baselines
from .stats import clusters_of, mean_ci
from .tasks import Task, spread_order

BATCH = 12
USED_BEFORE = date(2025, 6, 30)  # quarters after this were in the teamwork test


def total_cost(tasks, members, models, store, histories) -> float:
    return sum(estimate_cost(tasks, members, 0, models, store, histories, view=v) for v in VIEWS)


def rows_of(results: Path, name: str, view: str) -> list[dict]:
    path = results / f"{name}-{view}" / "predictions.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


def run_all(tasks, members, llm, store, histories, results: Path, name: str, workers: int, log=print) -> None:
    tasks = spread_order(tasks)
    for start in range(0, len(tasks), BATCH):
        batch = tasks[start:start + BATCH]
        log(f"Tasks {start + 1} to {start + len(batch)} of {len(tasks)}  (spent ${llm.spent_usd:.2f})")
        for view in VIEWS:
            folder = results / f"{name}-{view}"
            folder.mkdir(parents=True, exist_ok=True)
            llm.log_path = folder / "llm_calls.jsonl"
            run(batch, members, llm, store, histories, folder / "predictions.jsonl", "reading",
                workers=workers, view=view,
                log=lambda m: log(m) if not m.startswith("  ") or "skipped" in m else None)
            if not {t.task_id for t in batch} & {r["task_id"] for r in rows_of(results, name, view)}:
                log("Nothing in this batch worked, so stopping here. Rerun the same command to carry on.")
                return


def summarise(results: Path, name: str, tasks: list[Task], tough: dict[str, float]) -> dict:
    return summarise_rows({v: rows_of(results, name, v) for v in VIEWS}, tasks, tough,
                          baselines(tasks)["recent_base_rate"])


def summarise_rows(rows: dict[str, list[dict]], tasks: list[Task], tough: dict[str, float],
                   past: dict[str, float]) -> dict:
    found = {v: {r["task_id"]: r for r in rows[v] if r["p"] is not None} for v in VIEWS}
    ids = set.intersection(*(set(f) for f in found.values())) & set(tough)
    chosen = sorted((t for t in tasks if t.task_id in ids and t.label is not None), key=lambda t: t.task_id)
    if len(chosen) < 30:
        raise ValueError(f"Only {len(chosen)} tasks are finished in all three versions. At least 30 are needed.")
    ys = [t.label for t in chosen]
    clusters = clusters_of([found["words"][t.task_id] for t in chosen])
    ps = {v: [found[v][t.task_id]["p"] for t in chosen] for v in VIEWS}
    ps |= {"tougher regression": [tough[t.task_id] for t in chosen],
           "past share of rises": [past[t.task_id] for t in chosen]}
    sq = {k: [(p - y) ** 2 for p, y in zip(v, ys)] for k, v in ps.items()}

    def gap(a: str, b: str) -> dict:
        return mean_ci([x - z for x, z in zip(sq[a], sq[b])], clusters)

    def adds(view: str, keep=lambda t: True) -> dict:
        idx = [i for i, t in enumerate(chosen) if keep(t)]
        if len(idx) < 30:
            return {"n": len(idx), "points": None, "ci95": None}
        return {"n": len(idx), **information_added([chosen[i] for i in idx], [ps["tougher regression"][i] for i in idx],
                                                   [ps[view][i] for i in idx])}
    q1, q2 = adds("words"), gap("everything", "numbers")
    answers = [m for v in VIEWS for t in chosen for m in found[v][t.task_id]["members"]]
    return {"tasks": len(chosen), "quarters": len(set(clusters["quarters"])),
            "share_up": round(statistics.fmean(ys), 3),
            "versions": {k: {"brier": round(statistics.fmean(sq[k]), 4),
                             "average_forecast": round(statistics.fmean(v), 3),
                             "ranking": round(ranking(v, ys) or 0, 3)} for k, v in ps.items()},
            "question_1_do_words_alone_add": {**q1, "answer": "yes" if q1["ci95"][0] > 0 else "no"},
            "question_2_do_filings_help": {**q2, "answer": "yes" if q2["ci95"][1] < 0 else "no"},
            "words_minus_past_share": gap("words", "past share of rises"),
            "numbers_add": adds("numbers"), "everything_adds": adds("everything"),
            "everything_adds_on_new_quarters": adds("everything", lambda t: t.period_end <= USED_BEFORE),
            "answers": {"total": len(answers), "unreadable": sum(not m["parse_ok"] for m in answers),
                        "cut_off": sum(m.get("finish_reason") == "length" for m in answers)}}


def describe(out: dict) -> str:
    names = {"numbers": "AI, numbers only", "words": "AI, words only", "everything": "AI, everything"}
    lines = [f"{out['tasks']} tasks over {out['quarters']} quarters finished in all three versions; "
             f"EPS rose in {out['share_up']:.0%}", "",
             f"  {'':24}{'Brier':>8}{'average forecast':>20}{'ranking':>10}"]
    lines += [f"  {names.get(k, k):24}{v['brier']:>8.4f}{v['average_forecast']:>20.0%}{v['ranking']:>10.3f}"
              for k, v in out["versions"].items()]
    q1, q2 = out["question_1_do_words_alone_add"], out["question_2_do_filings_help"]
    lines += ["", "The two planned questions",
              f"  1. Do words alone tell us something the numbers don't?  {q1['answer'].upper()}",
              f"     {q1['points']:+.1f} points {q1['ci95']}  (holding the tougher regression fixed)",
              f"  2. Do the filings make the forecasts better?  {q2['answer'].upper()}",
              f"     everything minus numbers {q2['mean']:+.4f} {q2['ci95']}  (would usually only reveal "
              f"{q2['detectable']:.3f} or more)", "",
              "For background (not planned tests)",
              f"  Words only, minus the past share of rises: {out['words_minus_past_share']['mean']:+.4f} "
              f"{out['words_minus_past_share']['ci95']}",
              "  Points each version adds to the tougher regression:"]
    for key, text in (("numbers_add", "numbers only"), ("everything_adds", "everything"),
                      ("everything_adds_on_new_quarters", "everything, on quarters not used before")):
        e = out[key]
        lines.append(f"    {text:42}" + (f"{e['points']:+.1f} {e['ci95']}  ({e['n']} tasks)" if e["ci95"]
                                         else f"too few tasks ({e['n']})"))
    a = out["answers"]
    lines += ["", f"Of {a['total']:,} answers, {a['unreadable']} couldn't be read and {a['cut_off']} were cut off."]
    return "\n".join(lines)
