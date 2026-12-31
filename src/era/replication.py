"""Publish the forecasts, and rebuild every headline table from them.

`era publish` runs where the experiments were run. It copies out only what may be shared:

  replication/tasks.csv          each forecast question, its outcome, and the regressions' and
                                 rules' forecasts (from public SEC data)
  replication/forecasts/*.csv    every probability every AI model gave, round by round
  replication/aggregates/*.json  averages from the I/B/E/S experiments, and nothing else
  replication/MANIFEST.json      models, settings, hosts, dates, tokens, cost, file fingerprints

I/B/E/S estimates are licensed. Which firms beat them is derived from licensed data too, so the
AI's answers to "will it beat analysts?" are published without the outcomes.

`era rebuild` needs only that folder: no keys, no downloads, no model calls.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import robustness
from .config import ModelSpec
from .link import link
from .reading import summarise_rows as summarise_reading
from .scoring import baselines, metrics
from .stats import clusters_of, mean_ci
from .tasks import Task, quarter_of
from .teamwork import ARMS, summarise_rows as summarise_teamwork

VIEWS = ("numbers", "words", "everything")
TEAMWORK = [f"teamwork-{arm}" for arm in ARMS]
READING = [f"reading-{view}" for view in VIEWS]
ANALYSTS = ["ai-analysts-2", "ai-told"]
RUNS = TEAMWORK + READING + ANALYSTS
PILOT_SIZE = 40
FIRST_READING_RESULT = 399  # tasks finished when result 6 was first published
RULES = ("persistence", "firm_base_rate", "recent_base_rate")
ANSWER_COLUMNS = ["task_id", "ticker", "quarter", "period_end", "eps_rose", "made_at", "round", "member",
                  "model", "sample", "probability", "finish_reason"]
TASK_COLUMNS = ["task_id", "ticker", "as_of", "period_end", "quarter", "eps", "eps_year_ago", "eps_rose",
                "reported_on", "q4_derived", "regression", "tougher_regression", *RULES, "in_reading_test"]


# ---------------------------------------------------------------- publishing

def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _answers(rows: list[dict]) -> list[dict]:
    out = []
    for r in sorted(rows, key=lambda r: (r["made_at"], r["task_id"])):
        for k, x in enumerate(r.get("rounds", [{"members": r["members"]}])):
            for i, m in enumerate(x["members"]):
                out.append({"task_id": r["task_id"], "ticker": r["ticker"], "quarter": r["quarter"],
                            "period_end": r["period_end"], "eps_rose": "" if r["label"] is None else r["label"],
                            "made_at": r["made_at"], "round": k, "member": i, "model": m["model_key"],
                            "sample": m["sample_idx"],
                            "probability": "" if m["probability"] is None else m["probability"],
                            "finish_reason": m.get("finish_reason", "")})
    return out


def _calls(path: Path) -> dict:
    """Tokens, cost and who served the calls, from a run's log. Read line by line: logs are big."""
    paid, cost, tokens, hosts = 0, 0.0, [0, 0], defaultdict(Counter)
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                if c["cached"]:
                    continue
                paid += 1
                cost += c["cost_usd"]
                tokens[0] += c["input_tokens"]
                tokens[1] += c["output_tokens"]
                hosts[c["model_key"]][c.get("host") or "not recorded"] += 1
    return {"paid_calls": paid, "input_tokens": tokens[0], "output_tokens": tokens[1],
            "cost_usd": round(cost, 2), "served_by": {k: dict(v) for k, v in hosts.items()}}


def _commit(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def fingerprint(path: Path) -> str:
    """SHA-256 of the text with Unix line endings, so Windows and Linux agree."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def publish(results: Path, tasks: list[Task], regression: dict[str, float], tough: dict[str, float],
            reading_ids: set[str], docs: Path, out: Path, root: Path) -> dict:
    rules = baselines(tasks)
    kept = [t for t in tasks if t.task_id in regression and t.task_id in tough and t.label is not None]
    _write_csv(out / "tasks.csv", TASK_COLUMNS, [{
        "task_id": t.task_id, "ticker": t.ticker, "as_of": t.as_of, "period_end": t.period_end,
        "quarter": quarter_of(t.period_end), "eps": t.target_eps, "eps_year_ago": t.prior_year_eps,
        "eps_rose": t.label, "reported_on": t.reported_on, "q4_derived": int(t.derived),
        "regression": round(regression[t.task_id], 6), "tougher_regression": round(tough[t.task_id], 6),
        **{r: round(rules[r][t.task_id], 6) for r in RULES},
        "in_reading_test": int(t.task_id in reading_ids)} for t in kept])

    runs = {}
    for name in RUNS:
        folder = results / name
        if not (folder / "predictions.jsonl").exists():
            continue
        rows = [json.loads(l) for l in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l]
        if name in ANALYSTS:
            assert all(r["label"] is None for r in rows), "analyst outcomes must never be published"
        _write_csv(out / "forecasts" / f"{name}.csv", ANSWER_COLUMNS, _answers(rows))
        runs[name] = {"settings": json.loads((folder / "run.json").read_text(encoding="utf-8")),
                      "forecasts": len(rows), "first_made": min(r["made_at"] for r in rows),
                      "last_made": max(r["made_at"] for r in rows), **_calls(folder / "llm_calls.jsonl")}

    aggregates = out / "aggregates"
    aggregates.mkdir(parents=True, exist_ok=True)
    sources = {"analysts-regression.json": docs / "consensus.json",
               **{f"{n}.json": results / n / "link.json" for n in ANALYSTS}}
    for name, source in sources.items():
        if source.exists():
            (aggregates / name).write_text(json.dumps(json.loads(source.read_text(encoding="utf-8")), indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    files = sorted(p for p in out.rglob("*") if p.suffix in (".csv", ".json") and p.name not in
                   ("MANIFEST.json", "headlines.json"))
    manifest = {"published_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "code_commit": _commit(root), "python": platform.python_version(),
                "packages": {p: version(p) for p in ("litellm", "numpy", "beautifulsoup4", "lxml")},
                "not_included": {
                    "I/B/E/S estimates, and which firms beat them": "licensed through WRDS; averages only",
                    "the models' written reasoning and the filings they read": "large; filings are free from the "
                                                                              "SEC with `era download`"},
                "runs": runs, "sha256": {p.relative_to(out).as_posix(): fingerprint(p) for p in files}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


# ---------------------------------------------------------------- reading it back

def verify(folder: Path) -> list[str]:
    """Files that are missing or differ from the manifest."""
    want = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))["sha256"]
    return [n for n, sha in want.items() if not (folder / n).exists() or fingerprint(folder / n) != sha]


def load_tasks_csv(folder: Path) -> tuple[list[Task], dict[str, dict[str, float]], set[str]]:
    tasks, forecasts, reading = [], defaultdict(dict), set()
    with (folder / "tasks.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tasks.append(Task(r["task_id"], r["ticker"], date.fromisoformat(r["as_of"]),
                              date.fromisoformat(r["period_end"]), float(r["eps"]), float(r["eps_year_ago"]),
                              int(r["eps_rose"]), date.fromisoformat(r["reported_on"]), None, bool(int(r["q4_derived"]))))
            for k in ("regression", "tougher_regression", *RULES):
                forecasts[k][r["task_id"]] = float(r[k])
            if r["in_reading_test"] == "1":
                reading.add(r["task_id"])
    return tasks, dict(forecasts), reading


def load_answers(folder: Path, name: str) -> list[dict]:
    """A run's CSV, back in the shape the analysis code uses."""
    path = folder / "forecasts" / f"{name}.csv"
    if not path.exists():
        return []
    rows: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = rows.setdefault(r["task_id"], {
                "task_id": r["task_id"], "ticker": r["ticker"], "quarter": r["quarter"], "period_end": r["period_end"],
                "made_at": r["made_at"], "label": int(r["eps_rose"]) if r["eps_rose"] else None, "rounds": []})
            while len(row["rounds"]) <= int(r["round"]):
                row["rounds"].append({"members": []})
            p = float(r["probability"]) if r["probability"] else None
            row["rounds"][int(r["round"])]["members"].append(
                {"model_key": r["model"], "sample_idx": int(r["sample"]), "probability": p, "parse_ok": p is not None,
                 "finish_reason": r["finish_reason"]})
    for row in rows.values():
        for x in row["rounds"]:
            ps = [m["probability"] for m in x["members"] if m["parse_ok"]]
            mean = sum(ps) / len(ps) if ps else None
            x |= {"p": mean, "dispersion": (sum((p - mean) ** 2 for p in ps) / len(ps)) ** 0.5 if ps else 0.0}
        row |= {"p": row["rounds"][-1]["p"], "members": row["rounds"][-1]["members"]}
    return list(rows.values())


def first_finished(rows: list[list[dict]], n: int) -> set[str]:
    """The first n tasks to be finished in every one of these runs."""
    when: dict[str, list[str]] = defaultdict(list)
    for run in rows:
        for r in run:
            if r["p"] is not None:
                when[r["task_id"]].append(r["made_at"])
    done = sorted((max(t), i) for i, t in when.items() if len(t) == len(rows))
    return {i for _, i in done[:n]}


def rebuild(folder: Path, models: dict[str, ModelSpec]) -> dict:
    """Every headline number, from the published files alone."""
    tasks, fc, reading_ids = load_tasks_csv(folder)
    test = [t for t in tasks if t.period_end > date(2017, 12, 31)]
    ys = [t.label for t in test]
    clusters = {"firms": [t.ticker for t in test], "quarters": [quarter_of(t.period_end) for t in test]}
    ps = {k: [v[t.task_id] for t in test] for k, v in fc.items()}

    def gap(a: str, b: str) -> dict:
        return mean_ci([(p - y) ** 2 - (q - y) ** 2 for p, q, y in zip(ps[a], ps[b], ys)], clusters)
    out: dict = {"1_last_year_regression": {
        "scores": {k: metrics(v, ys) for k, v in ps.items()},
        "regression_minus_persistence": gap("regression", "persistence"),
        "tougher_minus_regression": gap("tougher_regression", "regression")}}

    for name in ("analysts-regression", *ANALYSTS):
        path = folder / "aggregates" / f"{name}.json"
        if path.exists():
            key = "2_analyst_regression" if name == "analysts-regression" else f"3_{name}"
            out[key] = json.loads(path.read_text(encoding="utf-8"))

    team = {arm: load_answers(folder, f"teamwork-{arm}") for arm in ARMS}
    if all(team.values()):
        out["4_teamwork"] = summarise_teamwork(team, fc["regression"])
        out["4_robustness"] = robustness.debate(team, first_finished(list(team.values()), PILOT_SIZE))
        out["5_against_regression"] = link(team["diverse-debate"], tasks, fc["regression"], models)
        out["5_against_tougher_regression"] = link(team["diverse-debate"], tasks, fc["tougher_regression"], models)
    read = {v: load_answers(folder, f"reading-{v}") for v in VIEWS}
    if all(read.values()):
        out["6_reading"] = summarise_reading(read, tasks, fc["tougher_regression"], fc["recent_base_rate"])
        out["6_robustness"] = robustness.reading(read, tasks, fc["tougher_regression"])
        out["6_missing_cases"] = robustness.missing_cases(
            [t for t in tasks if t.task_id in reading_ids],
            first_finished(list(read.values()), FIRST_READING_RESULT), fc["tougher_regression"])
    return out
