"""Live forecasts: lock predictions BEFORE results exist, then mark them afterwards.

This is the strongest answer to "did the model just remember it?": nobody can train on a
number that hasn't been published. Lock the forecasts, commit and push them, and GitHub
records when they were made.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

from .sec import SecClient, _all_filings, cik_map
from .tasks import EpsObs, Task, load_tasks, resolve_task, save_tasks


def first_release_date(client: SecClient, ticker: str, period_end: date, data_dir: Path) -> date | None:
    """When the quarter's results first became public: the earliest results 8-K (Item 2.02),
    10-Q or 10-K filed after the quarter ended. Pre-announcements count, to be safe."""
    filings = _all_filings(client, cik_map(client, data_dir)[ticker], period_end)
    dates = [date.fromisoformat(f["filingDate"]) for f in filings
             if f["form"] in ("10-Q", "10-K") or (f["form"] == "8-K" and "2.02" in (f["items"] or ""))]
    return min((d for d in dates if d > period_end), default=None)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(run_dir: Path, tasks_path: Path, out_dir: Path) -> dict:
    """Copy a live run into forecasts/ with a fingerprint. Refuses to overwrite."""
    if out_dir.exists():
        raise ValueError(f"{out_dir} already exists. Locked forecasts are never replaced; use a new name.")
    rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text().splitlines() if l]
    if any(r["label"] is not None for r in rows):
        raise ValueError("Some of these outcomes are already known, so there is nothing to lock.")
    ids = {r["task_id"] for r in rows}
    out_dir.mkdir(parents=True)
    (out_dir / "predictions.jsonl").write_bytes((run_dir / "predictions.jsonl").read_bytes())
    (out_dir / "run.json").write_bytes((run_dir / "run.json").read_bytes())
    save_tasks([t for t in load_tasks(tasks_path) if t.task_id in ids], out_dir / "tasks.jsonl")
    info = {"locked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "forecasts": len(rows), "sha256": _sha(out_dir / "predictions.jsonl")}
    (out_dir / "LOCK.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def resolve(locked: Path, histories: dict[str, list[EpsObs]], released: dict[str, date | None],
            out_dir: Path) -> dict:
    """Fill in outcomes. Forecasts made on or after the day results came out are voided."""
    if _sha(locked / "predictions.jsonl") != json.loads((locked / "LOCK.json").read_text())["sha256"]:
        raise ValueError(f"{locked}/predictions.jsonl changed after it was locked.")
    tasks = {t.task_id: resolve_task(t, histories.get(t.ticker, [])) for t in load_tasks(locked / "tasks.jsonl")}
    rows, void = [], []
    for line in (locked / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        t, public = tasks[r["task_id"]], released.get(r["task_id"])
        if public and r["made_at"][:10] >= public.isoformat():
            void.append(r["task_id"])
            continue
        r |= {"label": t.label, "target_eps": t.target_eps,
              "reported_on": t.reported_on.isoformat() if t.reported_on else None}
        rows.append(r)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    save_tasks([t for t in tasks.values() if t.task_id not in void], out_dir / "tasks.jsonl")
    return {"forecasts": len(rows), "resolved": sum(r["label"] is not None for r in rows), "void": void}
