"""Command line: era download | tasks | run | score"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .config import DATA_DIR, RESULTS_DIR, ROOT, load_models


def _tickers(args) -> list[str]:
    if args.tickers:
        return [t.upper() for t in args.tickers]
    lines = (ROOT / "universe.txt").read_text().splitlines()
    return [l.strip().upper() for l in lines if l.strip() and not l.startswith("#")]


def _histories(tickers):
    from .tasks import quarterly_eps
    out = {}
    for t in tickers:
        p = DATA_DIR / "sec" / t / "companyfacts.json"
        out[t] = quarterly_eps(json.loads(p.read_text()), t) if p.exists() else []
    return out


def cmd_download(args):
    from .sec import SecClient, download_ticker
    client = SecClient()
    for t in _tickers(args):
        try:
            n = download_ticker(client, t, date.fromisoformat(args.since))
            print(f"{t}: {n} new documents")
        except Exception as e:  # one bad ticker shouldn't stop the batch
            print(f"{t}: FAILED ({e})")


def cmd_tasks(args):
    from .tasks import build_tasks, save_tasks
    tasks = []
    for t, hist in _histories(_tickers(args)).items():
        tasks += build_tasks(hist, date.fromisoformat(args.start), date.fromisoformat(args.end))
    tasks.sort(key=lambda t: (t.as_of, t.ticker))
    save_tasks(tasks, Path(args.out))
    up = sum(t.label for t in tasks)
    print(f"{len(tasks)} tasks -> {args.out}  (EPS up in {up}/{len(tasks)})")


def cmd_run(args):
    from .experiment import make_setup, run, run_debate
    from .llm import LLMClient
    from .store import PointInTimeStore
    from .tasks import load_tasks
    models = load_models()
    tasks = load_tasks(Path(args.tasks))[: args.limit or None]
    members = make_setup(args.setup, args.models, args.samples)
    out_dir = RESULTS_DIR / args.name
    llm = LLMClient(models, args.budget, out_dir / "llm_calls.jsonl")
    print(f"Setup {args.setup} ({args.protocol}): {members} on {len(tasks)} tasks, "
          f"budget ${args.budget}")
    common = dict(llm=llm, store=PointInTimeStore(),
                  histories=_histories({t.ticker for t in tasks}),
                  out_path=out_dir / "predictions.jsonl", setup_name=args.setup)
    if args.protocol == "debate":
        n = run_debate(tasks, members, args.rounds, **common)
    else:
        n = run(tasks, members, **common)
    print(f"{n} tasks done, spent ${llm.spent_usd:.3f}")


def cmd_score(args):
    from .scoring import score
    from .tasks import load_tasks
    rows = [json.loads(l) for l in (Path(args.run_dir) / "predictions.jsonl").read_text().splitlines() if l]
    report = score(rows, load_tasks(Path(args.tasks)), load_models())
    print(json.dumps(report, indent=2))
    (Path(args.run_dir) / "score.json").write_text(json.dumps(report, indent=2))


def cmd_compare(args):
    from .scoring import two_by_two

    def load(d):
        return [json.loads(l) for l in (Path(d) / "predictions.jsonl").read_text().splitlines() if l]
    report = two_by_two(load(args.same), load(args.diverse))
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


def main(argv=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(prog="era")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("download", help="fetch SEC filings + XBRL facts")
    d.add_argument("--tickers", nargs="*")
    d.add_argument("--since", default="2015-01-01")
    d.set_defaults(fn=cmd_download)

    t = sub.add_parser("tasks", help="build point-in-time prediction tasks")
    t.add_argument("--tickers", nargs="*")
    t.add_argument("--start", default="2018-01-01")
    t.add_argument("--end", default=date.today().isoformat())
    t.add_argument("--out", default=str(DATA_DIR / "tasks.jsonl"))
    t.set_defaults(fn=cmd_tasks)

    r = sub.add_parser("run", help="run setup A, B or C")
    r.add_argument("--setup", choices=["A", "B", "C"], required=True)
    r.add_argument("--models", nargs="+", default=["fake"])
    r.add_argument("--samples", type=int, default=3)
    r.add_argument("--protocol", choices=["independent", "debate"], default="independent")
    r.add_argument("--rounds", type=int, default=2, help="debate revision rounds")
    r.add_argument("--tasks", default=str(DATA_DIR / "tasks.jsonl"))
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--budget", type=float, default=2.0, help="USD cap for this run")
    r.add_argument("--name", required=True)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="score a run against baselines")
    s.add_argument("run_dir")
    s.add_argument("--tasks", default=str(DATA_DIR / "tasks.jsonl"))
    s.set_defaults(fn=cmd_score)

    c = sub.add_parser("compare", help="2x2: same vs different models, alone vs together")
    c.add_argument("--same", required=True, help="debate run using setup B")
    c.add_argument("--diverse", required=True, help="debate run using setup C")
    c.add_argument("--out")
    c.set_defaults(fn=cmd_compare)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
