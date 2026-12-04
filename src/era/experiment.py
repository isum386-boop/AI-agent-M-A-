"""Setups A / B / C. The only thing that differs between them is who answers.

  A: one model, one sample                 -> baseline
  B: one model, n samples (sample_idx 0..n-1) -> "is it just more samples?"
  C: n different models, one sample each   -> "does model diversity add anything?"

Everyone sees the identical context, prompt, and temperature. Sample 0 is shared via the
cache, so A's calls are reused by B and C (cheaper, and A is exactly nested in both).
"""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict
from pathlib import Path

from .agents import AnalystAgent, build_context
from .llm import BudgetExceeded, LLMClient
from .store import PointInTimeStore
from .tasks import EpsObs, Task


def make_setup(kind: str, models: list[str], samples: int = 3) -> list[tuple[str, int]]:
    kind = kind.upper()
    if kind == "A":
        return [(models[0], 0)]
    if kind == "B":
        return [(models[0], i) for i in range(samples)]
    if kind == "C":
        if len(models) < 2:
            raise ValueError("Setup C needs at least two models")
        return [(m, 0) for m in models]
    raise ValueError(f"Unknown setup {kind}")


def run(tasks: list[Task], members: list[tuple[str, int]], llm: LLMClient,
        store: PointInTimeStore, histories: dict[str, list[EpsObs]], out_path: Path,
        setup_name: str, log=print) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(l)["task_id"] for l in out_path.read_text().splitlines() if l}
    agents = {m: AnalystAgent(m) for m, _ in members}
    n = 0
    for t in tasks:
        if t.task_id in done:
            continue
        context = build_context(store, t, histories[t.ticker])
        try:
            preds = [agents[m].predict(llm, context, t, s) for m, s in members]
        except BudgetExceeded as e:
            log(f"Stopping: {e}")
            break
        ps = [p.probability for p in preds if p.parse_ok]
        row = {"task_id": t.task_id, "setup": setup_name, "ticker": t.ticker,
               "as_of": t.as_of.isoformat(), "reported_on": t.reported_on.isoformat(),
               "label": t.label,
               "p": statistics.fmean(ps) if ps else None,
               "dispersion": statistics.pstdev(ps) if len(ps) > 1 else 0.0,
               "members": [asdict(p) for p in preds]}
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        n += 1
        log(f"  {t.task_id}: p={row['p']}  label={t.label}  spent=${llm.spent_usd:.3f}")
    return n
