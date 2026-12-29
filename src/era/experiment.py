"""Who answers (setups A / B / C) x how they work (independent / reflect / debate).

Members:
  A: one model, one sample
  B: one model, n samples (sample_idx 0..n-1)    -> same model, n "analysts"
  C: n different models, one sample each         -> different models

Protocols:
  independent: each member answers alone; forecasts are averaged.
  debate:      round 0 is the independent run (same cached calls), then each member sees
               the others' anonymised estimates and reasoning and may revise, for R rounds.
  reflect:     the placebo. Same rounds and near-identical wording, but nobody sees anyone
               else. Debate can beat round 0 just because models got a second look; only
               debate minus reflect is the effect of hearing from colleagues.

Context, prompts and tasks are held fixed across all of them.
"""
from __future__ import annotations

import json
import statistics
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from .agents import (BASE_RATE, VIEWS, DEBATE_ROUND, REFLECT_ROUND, AnalystAgent, Prediction, build_context,
                     format_peers, prompt_hash)
from .config import ModelSpec
from .llm import BudgetExceeded, LLMClient
from .store import PointInTimeStore
from .tasks import EpsObs, Task, quarter_of

EXPECTED_OUTPUT_TOKENS = 2_500  # reasoning included; only used for the cost estimate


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


def estimate_cost(tasks: list[Task], members: list[tuple[str, int]], rounds: int,
                  models: dict[str, ModelSpec], store: PointInTimeStore,
                  histories: dict[str, list[EpsObs]], recall: bool = False,
                  view: str = "everything") -> float:
    """Rough USD cost before anything is cached (about 3.5 characters per token)."""
    chars = [600 if recall else 1_000 + len(build_context(store, t, histories[t.ticker], view=view))
             for t in tasks]
    return sum((c / 3.5 * models[m].input_per_mtok + EXPECTED_OUTPUT_TOKENS * models[m].output_per_mtok)
               / 1e6 * (rounds + 1) for c in chars for m, _ in members)


def _check_config(out_path: Path, config: dict) -> None:
    """Refuse to append to a run made with different settings: the file would silently mix
    two experiments."""
    path = out_path.parent / "run.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = [k for k in sorted(old.keys() | config.keys()) if old.get(k) != config.get(k)]
        if diff:
            raise ValueError(f"{out_path.parent} was run with different settings "
                             f"({', '.join(diff)}). Use a new --name.")
    path.write_text(json.dumps(config, indent=2))


def run(tasks: list[Task], members: list[tuple[str, int]], llm: LLMClient,
        store: PointInTimeStore, histories: dict[str, list[EpsObs]], out_path: Path,
        setup_name: str, protocol: str = "independent", rounds: int = 0,
        recall: bool = False, question: str = "last_year",
        base_rate: bool = False, workers: int = 1, view: str = "everything", log=print) -> int:
    if any(t.target != "last_year" for t in tasks):
        raise ValueError("These tasks contain I/B/E/S data from WRDS, whose rules ban loading it "
                         "into generative AI tools. Use `era consensus` instead.")
    if protocol not in ("independent", "reflect", "debate"):
        raise ValueError(f"Unknown protocol {protocol}")
    if question not in ("last_year", "analysts"):
        raise ValueError(f"Unknown question {question}")
    if recall and question == "analysts":
        raise ValueError("--recall only works with the last_year question")
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view}")
    if view != "everything" and (recall or question != "last_year"):
        raise ValueError("Showing only words or numbers works with the last_year question")
    if base_rate and question != "analysts":
        raise ValueError("--tell-base-rate only works with --question analysts")
    if protocol == "independent":
        rounds = 0
    elif rounds < 1:
        raise ValueError(f"{protocol} needs at least one revision round")
    if protocol == "debate" and len(members) < 2:
        raise ValueError("Debate needs at least two members (use setup B or C)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _check_config(out_path, ({"base_rate": BASE_RATE} if base_rate else {})
                  | ({"view": view} if view != "everything" else {}) | {
        "setup": setup_name, "protocol": protocol, "rounds": rounds, "recall": recall, "question": question,
        "members": [list(m) for m in members], "prompts": prompt_hash(),
        "models": {m: [llm.models[m].litellm_id, llm.models[m].params] for m, _ in members}})
    done = ({json.loads(l)["task_id"] for l in out_path.read_text().splitlines() if l}
            if out_path.exists() else set())
    n = failures = 0
    waiting = iter([t for t in tasks if t.task_id not in done])
    running: dict = {}  # future -> task; results are handled here, one at a time
    stopped = False
    with (ThreadPoolExecutor(max_workers=workers) as outer,
          ThreadPoolExecutor(max_workers=workers * len(members)) as pool):
        while True:
            while not stopped and len(running) < workers and (t := next(waiting, None)):
                context = None if recall else build_context(store, t, histories[t.ticker], view=view)
                running[outer.submit(_answer, t, members, context, protocol, rounds, llm, pool,
                                     question, base_rate, view)] = t
            if not running:
                break
            future = next(iter(wait(running, return_when=FIRST_COMPLETED).done))
            t = running.pop(future)
            try:
                history = future.result()
            except BudgetExceeded as e:
                if not stopped:
                    log(f"Stopping: {e}")
                stopped = True
                continue
            except ValueError:
                raise
            except Exception as e:  # the API failed even after retries: skip, but don't grind on
                if stopped:
                    continue
                if type(e).__name__ == "AuthenticationError":
                    log("Stopping: the API key was refused. Check it is complete, still active and has "
                        f"credit. ({str(e)[:200]})")
                    stopped = True
                    continue
                failures += 1
                log(f"  {t.task_id}: skipped ({type(e).__name__}: {str(e)[:200]})")
                if failures == 3:
                    log("Stopping: three failures in a row. Fix the cause and rerun to resume.")
                    stopped = True
                continue
            failures = 0
            rnds = [summarise(h) for h in history]
            # Whether it beat analysts is only known on the computer holding the WRDS file, so
            # those rows carry no outcome; `era link` looks it up there.
            known = question == "last_year"
            row = {"task_id": t.task_id, "setup": setup_name, "protocol": protocol,
                   "context": "recall" if recall else "documents", "question": question,
                   "view": view, "ticker": t.ticker, "quarter": quarter_of(t.period_end),
                   "as_of": t.as_of.isoformat(), "period_end": t.period_end.isoformat(),
                   "reported_on": t.reported_on.isoformat() if t.reported_on else None,
                   "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "label": t.label if known else None,
                   "target_eps": t.target_eps if known else None, **rnds[-1]}
            if rounds:
                row |= {"rounds": rnds, "p_independent": rnds[0]["p"]}
            with out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n += 1
            trail = " -> ".join(f"{x['p']:.2f}" if x["p"] is not None else "?" for x in rnds)
            log(f"  {t.task_id}: p {trail}  label={row['label']}  spent=${llm.spent_usd:.3f}")
    return n


def _answer(t: Task, members, context, protocol: str, rounds: int, llm: LLMClient,
            pool: ThreadPoolExecutor, question: str, base_rate: bool, view: str) -> list[list[Prediction]]:
    """Every round's predictions, round 0 first."""
    agents = [AnalystAgent(m) for m, _ in members]
    convs = [a.base_messages(context, t, question, base_rate, view) for a in agents]

    def ask_all() -> list[Prediction]:
        return list(pool.map(lambda i: agents[i].ask(llm, convs[i], members[i][1]), range(len(members))))

    history = [ask_all()]
    for r in range(1, rounds + 1):
        current = history[-1]
        for i in range(len(members)):
            if protocol == "debate":
                peers = [p for j, p in enumerate(current) if j != i]
                text = DEBATE_ROUND.format(round=r, peers=format_peers(peers, f"{t.task_id}|{i}|{r}"))
            else:
                text = REFLECT_ROUND.format(round=r)
            convs[i] = convs[i] + [{"role": "assistant", "content": current[i].raw or "(no answer)"},
                                   {"role": "user", "content": text}]
        history.append(ask_all())
    return history
