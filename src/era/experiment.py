"""Who answers (setups A / B / C) x how they work (independent / debate).

Members:
  A: one model, one sample
  B: one model, n samples (sample_idx 0..n-1)    -> same model, n "analysts"
  C: n different models, one sample each         -> different models

Protocols:
  independent: each member answers alone; forecasts are averaged.
  debate:      round 0 is identical to independent (same cached calls), then each member
               sees the others' anonymised estimates and reasoning and revises, for R rounds.

So one debate run yields BOTH conditions on the same tasks (round 0 = alone, round R =
together), and running debate with B and with C gives the 2x2:
  {alone, together} x {same model, different models}.
Everything else (context, prompt, temperature) is held fixed.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from .agents import DEBATE_ROUND, AnalystAgent, Prediction, build_context, format_peers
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


def summarise(preds: list[Prediction]) -> dict:
    ps = [p.probability for p in preds if p.parse_ok]
    return {"p": statistics.fmean(ps) if ps else None,
            "dispersion": statistics.pstdev(ps) if len(ps) > 1 else 0.0,
            "members": [p.to_json() for p in preds]}


def _done(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    return {json.loads(l)["task_id"] for l in out_path.read_text().splitlines() if l}


def _row(t: Task, setup_name: str, protocol: str) -> dict:
    return {"task_id": t.task_id, "setup": setup_name, "protocol": protocol, "ticker": t.ticker,
            "as_of": t.as_of.isoformat(), "reported_on": t.reported_on.isoformat(),
            "label": t.label}


def run(tasks: list[Task], members: list[tuple[str, int]], llm: LLMClient,
        store: PointInTimeStore, histories: dict[str, list[EpsObs]], out_path: Path,
        setup_name: str, log=print) -> int:
    """Independent protocol."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done, agents, n = _done(out_path), {m: AnalystAgent(m) for m, _ in members}, 0
    for t in tasks:
        if t.task_id in done:
            continue
        context = build_context(store, t, histories[t.ticker])
        try:
            preds = [agents[m].predict(llm, context, t, s) for m, s in members]
        except BudgetExceeded as e:
            log(f"Stopping: {e}")
            break
        row = {**_row(t, setup_name, "independent"), **summarise(preds)}
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        n += 1
        log(f"  {t.task_id}: p={row['p']}  label={t.label}  spent=${llm.spent_usd:.3f}")
    return n


def run_debate(tasks: list[Task], members: list[tuple[str, int]], rounds: int, llm: LLMClient,
               store: PointInTimeStore, histories: dict[str, list[EpsObs]], out_path: Path,
               setup_name: str, log=print) -> int:
    if len(members) < 2:
        raise ValueError("Debate needs at least two members (use setup B or C)")
    if rounds < 1:
        raise ValueError("Debate needs at least one revision round")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done, agents, n = _done(out_path), {m: AnalystAgent(m) for m, _ in members}, 0
    for t in tasks:
        if t.task_id in done:
            continue
        context = build_context(store, t, histories[t.ticker])
        try:
            convs = [agents[m].base_messages(context, t) for m, _ in members]
            current = [agents[m].ask(llm, convs[i], s) for i, (m, s) in enumerate(members)]
            history = [current]
            for r in range(1, rounds + 1):
                nxt = []
                for i, (m, s) in enumerate(members):
                    peers = [p for j, p in enumerate(current) if j != i]
                    convs[i] = convs[i] + [
                        {"role": "assistant", "content": current[i].raw or "(no answer)"},
                        {"role": "user", "content": DEBATE_ROUND.format(
                            round=r, peers=format_peers(peers, f"{t.task_id}|{i}|{r}"))}]
                    nxt.append(agents[m].ask(llm, convs[i], s))
                current = nxt
                history.append(current)
        except BudgetExceeded as e:
            log(f"Stopping: {e}")
            break
        rnds = [summarise(h) for h in history]
        row = {**_row(t, setup_name, "debate"), "rounds": rnds,
               "p": rnds[-1]["p"], "dispersion": rnds[-1]["dispersion"],
               "members": rnds[-1]["members"], "p_independent": rnds[0]["p"]}
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        n += 1
        trail = " -> ".join(f"{x['p']:.2f}" if x["p"] is not None else "?" for x in rnds)
        log(f"  {t.task_id}: p {trail}  label={t.label}  spent=${llm.spent_usd:.3f}")
    return n
