"""A forward test: lock forecasts before companies report, then score them.

Nobody can have trained on a number that hasn't been published. Each season three forecasts are
made for the same firms on the same day:

  regression  the tougher regression, fitted on every result published so far
  ai          gpt-oss reading everything, two answers averaged (as in result 6)
  blend       the plain average of the two

The plan, including what counts as an answer, is in forecasts/PLAN.md. Locked files carry
fingerprints, and GitHub records when they were pushed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
from datetime import date, datetime, timezone
from pathlib import Path

from .sec import SecClient, _all_filings, cik_map
from .stats import mean_ci
from .tasks import EpsObs, Task, load_tasks, quarter_of, resolve_task, save_tasks

FORECASTERS = ("regression", "ai", "blend")
SEASONS_NEEDED = 4


def first_release_date(client: SecClient, ticker: str, period_end: date, data_dir: Path) -> date | None:
    """When the quarter's results first became public: the earliest results 8-K (Item 2.02),
    10-Q or 10-K filed after the quarter ended. Pre-announcements count, to be safe."""
    filings = _all_filings(client, cik_map(client, data_dir)[ticker], period_end)
    dates = [date.fromisoformat(f["filingDate"]) for f in filings
             if f["form"] in ("10-Q", "10-K") or (f["form"] == "8-K" and "2.02" in (f["items"] or ""))]
    return min((d for d in dates if d > period_end), default=None)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def lock(rows: list[dict], run_config: dict, tasks: list[Task], regression: dict[str, float],
         past: dict[str, float], out_dir: Path) -> dict:
    """Write one season's forecasts with fingerprints. Refuses to overwrite."""
    if out_dir.exists():
        raise ValueError(f"{out_dir} already exists. Locked forecasts are never replaced; use a new name.")
    if any(r["label"] is not None for r in rows):
        raise ValueError("Some of these outcomes are already known, so there is nothing to lock.")
    rows = [r for r in rows if r["p"] is not None and r["task_id"] in regression]
    if not rows:
        raise ValueError("No forecasts to lock.")
    ids = {r["task_id"] for r in rows}
    out_dir.mkdir(parents=True)
    with (out_dir / "forecasts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task_id", "ticker", "quarter_ends", "made_at", *FORECASTERS, "past_share_of_rises"])
        for r in sorted(rows, key=lambda r: r["task_id"]):
            a, b = regression[r["task_id"]], r["p"]
            w.writerow([r["task_id"], r["ticker"], r["period_end"], r["made_at"], round(a, 4), round(b, 4),
                        round((a + b) / 2, 4), round(past[r["task_id"]], 4)])
    save_tasks([t for t in tasks if t.task_id in ids], out_dir / "tasks.jsonl")
    (out_dir / "run.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    info = {"locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "forecasts": len(rows),
            "sha256": {n: _sha(out_dir / n) for n in ("forecasts.csv", "tasks.jsonl", "run.json")}}
    (out_dir / "LOCK.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def resolve(locked: Path, histories: dict[str, list[EpsObs]], released: dict[str, date | None]) -> tuple[list[dict], list[str]]:
    """(forecasts with outcomes where known, forecasts voided for being too late)."""
    for name, sha in json.loads((locked / "LOCK.json").read_text(encoding="utf-8"))["sha256"].items():
        if _sha(locked / name) != sha:
            raise ValueError(f"{locked}/{name} changed after it was locked.")
    tasks = {t.task_id: resolve_task(t, histories.get(t.ticker, [])) for t in load_tasks(locked / "tasks.jsonl")}
    rows, void = [], []
    with (locked / "forecasts.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t, public = tasks[r["task_id"]], released.get(r["task_id"])
            if public and r["made_at"][:10] >= public.isoformat():
                void.append(r["task_id"])
                continue
            rows.append({"season": locked.name, "ticker": r["ticker"], "quarter": quarter_of(t.period_end),
                         "label": t.label, **{k: float(r[k]) for k in (*FORECASTERS, "past_share_of_rises")}})
    return rows, void


def score(rows: list[dict]) -> dict:
    """Pool every season so far. The verdict waits for SEASONS_NEEDED, whatever the numbers say."""
    done = [r for r in rows if r["label"] is not None]
    seasons = sorted({r["season"] for r in done})
    out: dict = {"forecasts": len(rows), "with_results": len(done), "seasons": seasons}
    if len(done) < 2:
        return out
    sq = {k: [(r[k] - r["label"]) ** 2 for r in done] for k in (*FORECASTERS, "past_share_of_rises")}
    clusters = {"firms": [r["ticker"] for r in done], "quarters": [r["quarter"] for r in done]}

    def gap(a: str, b: str) -> dict:
        return mean_ci([x - y for x, y in zip(sq[a], sq[b])], clusters)
    main = gap("blend", "regression")
    finished = len(seasons) >= SEASONS_NEEDED and len(done) == len(rows)
    return out | {"share_up": round(statistics.fmean(r["label"] for r in done), 3),
                  "brier": {k: round(statistics.fmean(v), 4) for k, v in sq.items()},
                  "main_blend_minus_regression": main, "ai_minus_regression": gap("ai", "regression"),
                  "verdict": ("too early: the plan waits for four full seasons" if not finished else
                              "yes: adding AI improved the forecasts" if main["ci95"][1] < 0 else
                              "no clear improvement from adding AI")}
