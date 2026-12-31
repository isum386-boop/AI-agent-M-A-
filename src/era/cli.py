"""Command line. Run `era --help` for the list of commands."""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .config import DATA_DIR, FORECASTS_DIR, RESULTS_DIR, ROOT, load_models


def _tickers(args) -> list[str]:
    if args.tickers:
        return [t.upper() for t in args.tickers]
    lines = (ROOT / "universe.txt").read_text().splitlines()
    return [l.strip().upper() for l in lines if l.strip() and not l.startswith("#")]


def _facts(ticker) -> dict:
    p = DATA_DIR / "sec" / ticker / "companyfacts.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _histories(tickers):
    from .tasks import quarterly_eps
    return {t: quarterly_eps(_facts(t), t) for t in tickers}


def _regression() -> dict[str, float] | None:
    """The regression's saved forecasts, once `era model` has been run."""
    p = DATA_DIR / "regression.json"
    return json.loads(p.read_text()) if p.exists() else None


def _models(names):
    models = load_models()
    unknown = [m for m in names if m not in models]
    if unknown:
        raise SystemExit(f"Not in models.toml: {', '.join(unknown)}")
    unfilled = [m for m in names if "FILL-ME" in models[m].litellm_id]
    if unfilled:
        raise SystemExit(f"Fill in litellm_id in models.toml for: {', '.join(unfilled)}")
    return models


def _need_keys(models, names) -> None:
    from .llm import key_problem
    problem = key_problem([models[m] for m in names], ROOT / ".env")
    if problem:
        raise SystemExit(problem)


def _with_filings(tasks, store):
    return [t for t in tasks if store.documents(t.ticker, t.as_of, {"8-K-earnings"}, 1)
            and store.documents(t.ticker, t.as_of, {"10-Q", "10-K"}, 1)]


def _pick_tasks(args, models, names, store, recall=False):
    """The run's tasks: optionally only quarters no model could have trained on, then sampled."""
    from .tasks import load_tasks, quarter_of, spread_sample
    tasks = load_tasks(Path(args.tasks))
    if args.window == "unseen":
        dates = {m: models[m].clean_after for m in names}
        missing = [m for m, d in dates.items() if d is None]
        if missing:
            raise SystemExit(f"Need training_cutoff or released in models.toml for: {', '.join(missing)}")
        start = max(dates.values())
        tasks = [t for t in tasks if t.period_end > start]
        print(f"Unseen by every model: {len(tasks)} tasks for quarters ending after {start}")
    if not recall:  # without filings a model would only see the EPS history
        ready = _with_filings(tasks, store)
        if len(ready) < len(tasks):
            print(f"Left out {len(tasks) - len(ready)} tasks with no filings on disk from before "
                  "their date (`era download --since` an earlier date to include them)")
        tasks = ready
    tasks = spread_sample(tasks, args.limit)
    if not tasks:
        raise SystemExit("No tasks to run.")
    print(f"{len(tasks)} tasks from {len({t.ticker for t in tasks})} firms and "
          f"{len({quarter_of(t.period_end) for t in tasks})} quarters")
    return tasks


def cmd_download(args):
    from .sec import download_facts, download_ticker
    client = _sec(args.contact)
    for t in _tickers(args):
        try:
            if args.facts_only:
                download_facts(client, t)
                print(f"{t}: EPS history")
            else:
                print(f"{t}: {download_ticker(client, t, date.fromisoformat(args.since))} new documents")
        except Exception as e:  # one bad ticker shouldn't stop the batch
            print(f"{t}: FAILED ({e})")


def cmd_tasks(args):
    from .tasks import build_tasks, quarter_of, save_tasks, upcoming_task
    histories = _histories(_tickers(args))
    if args.upcoming:
        from .live import first_release_date
        from .sec import SecClient
        client, tasks = SecClient(), []
        for hist in histories.values():
            t = upcoming_task(hist, date.today()) if hist else None
            if t is None:
                continue
            public = first_release_date(client, t.ticker, t.period_end, DATA_DIR)
            if public:
                print(f"  {t.ticker}: quarter ending {t.period_end} already reported on {public}, skipped")
            else:
                tasks.append(t)
        out = Path(args.out or DATA_DIR / "upcoming.jsonl")
        save_tasks(tasks, out)
        print(f"{len(tasks)} unreported quarters -> {out}")
        return
    tasks = [x for hist in histories.values()
             for x in build_tasks(hist, date.fromisoformat(args.start), date.fromisoformat(args.end))]
    tasks.sort(key=lambda t: (t.as_of, t.ticker))
    out = Path(args.out or DATA_DIR / "tasks.jsonl")
    save_tasks(tasks, out)
    print(f"{len(tasks)} tasks -> {out}: {len({t.ticker for t in tasks})} firms, "
          f"{len({quarter_of(t.period_end) for t in tasks})} quarters, "
          f"EPS up in {sum(t.label for t in tasks) / max(len(tasks), 1):.0%}")


def cmd_run(args):
    from .experiment import estimate_cost, make_setup, run
    from .llm import LLMClient
    from .store import PointInTimeStore
    models = _models(args.models)
    members = make_setup(args.setup, args.models, args.samples)
    store = PointInTimeStore()
    tasks = _pick_tasks(args, models, args.models, store, args.recall)
    rounds = 0 if args.protocol == "independent" else args.rounds
    histories = _histories({t.ticker for t in tasks})
    cost = estimate_cost(tasks, members, rounds, models, store, histories, args.recall)
    print(f"Setup {args.setup} ({args.protocol}): {', '.join(f'{m}#{i}' for m, i in members)}, "
          f"{len(tasks) * len(members) * (rounds + 1)} calls, roughly ${cost:.2f} before caching, "
          f"budget ${args.budget:.2f}")
    if args.dry_run:
        return
    _need_keys(models, args.models)
    out_dir = RESULTS_DIR / args.name
    llm = LLMClient(models, args.budget, out_dir / "llm_calls.jsonl")
    n = run(tasks, members, llm, store, histories, out_dir / "predictions.jsonl", args.setup,
            args.protocol, args.rounds, args.recall, args.question, args.tell_base_rate, args.workers)
    print(f"{n} tasks done, spent ${llm.spent_usd:.3f}")


def cmd_teamwork(args):
    from .llm import LLMClient
    from .store import PointInTimeStore
    from .teamwork import describe, run_all, summarise, teams, total_cost
    models = _models([args.same, *args.models])
    if len(args.models) < 2:
        raise SystemExit("Give at least two --models.")
    if not args.report_only:
        store, args.window = PointInTimeStore(), "unseen"
        tasks = _pick_tasks(args, models, [args.same, *args.models], store)
        histories, team = _histories({t.ticker for t in tasks}), teams(args.same, args.models)
        cost = total_cost(tasks, team, args.rounds, models, store, histories)
        print(f"Comparing {len(args.models)} copies of {args.same} with {', '.join(args.models)}")
        print(f"Roughly ${cost:.2f} in total, less anything already done; budget ${args.budget:.2f}\n")
        if args.dry_run:
            return
        _need_keys(models, [args.same, *args.models])
        llm = LLMClient(models, args.budget, RESULTS_DIR / f"{args.name}.log.jsonl")
        run_all(tasks, team, args.rounds, llm, store, histories, RESULTS_DIR, args.name, args.workers)
        print(f"Spent ${llm.spent_usd:.2f}\n")
    out = summarise(RESULTS_DIR, args.name, _regression())
    (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(describe(out, args.same, args.models))


def cmd_reading(args):
    from .experiment import make_setup
    from .llm import LLMClient
    from .reading import describe, run_all, summarise, total_cost
    from .store import PointInTimeStore
    from .tasks import load_tasks
    tough = DATA_DIR / "regression_tough.json"
    if not tough.exists():
        raise SystemExit("Run `uv run era model` first, so there is a regression to compare with.")
    models = _models([args.model])
    if not args.report_only:
        store, args.window = PointInTimeStore(), "unseen"
        tasks = _pick_tasks(args, models, [args.model], store)
        histories, members = _histories({t.ticker for t in tasks}), make_setup("B", [args.model], args.samples)
        print(f"{args.model} answers {args.samples} times for each of three versions: numbers, words, everything")
        print(f"Roughly ${total_cost(tasks, members, models, store, histories):.2f} in total, less anything "
              f"already done; budget ${args.budget:.2f}\n")
        if args.dry_run:
            return
        _need_keys(models, [args.model])
        llm = LLMClient(models, args.budget, RESULTS_DIR / f"{args.name}.log.jsonl")
        run_all(tasks, members, llm, store, histories, RESULTS_DIR, args.name, args.workers)
        print(f"Spent ${llm.spent_usd:.2f}\n")
    out = summarise(RESULTS_DIR, args.name, load_tasks(Path(args.tasks)), json.loads(tough.read_text()))
    (RESULTS_DIR / f"{args.name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(describe(out))


def cmd_score(args):
    from .scoring import score
    from .tasks import load_tasks
    run_dir = Path(args.run_dir)
    tasks = {t.task_id: t for p in (Path(args.tasks), run_dir / "tasks.jsonl") if p.exists()
             for t in load_tasks(p)}
    report = score(_load_rows(run_dir), list(tasks.values()), load_models(), _regression())
    print(json.dumps(report, indent=2))
    (run_dir / "score.json").write_text(json.dumps(report, indent=2))


def cmd_baselines(args):
    from .scoring import baselines, metrics
    from .tasks import load_tasks
    tasks = load_tasks(Path(args.tasks))
    since = date.fromisoformat(args.since) if args.since else None
    chosen = [t for t in tasks if since is None or t.period_end > since]
    print(f"{len(chosen)} tasks" + (f" for quarters ending after {since}" if since else ""))
    rules, regression = baselines(tasks), _regression()
    if regression and all(t.task_id in regression for t in chosen):
        rules["regression"] = regression
    for name, ps in rules.items():
        m = metrics([ps[t.task_id] for t in chosen], [t.label for t in chosen])
        print(f"  {name:18} Brier {m['brier']:.4f}   accuracy {m['accuracy']:.1%}")


def _publish(result: dict, name: str, outcome: str, prefix: str = "") -> None:
    """Save the averages and charts to docs/, and print the headline."""
    from .charts import by_year_chart, effects_chart
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / f"{prefix}effects.svg").write_text(effects_chart(result["effects"], outcome))
    (out / f"{prefix}by_year.svg").write_text(by_year_chart(result["by_year"], result["rival"]))

    print(f"{result['tasks']} tasks over {result['quarters']} quarters it hadn't seen; "
          f"the answer was yes in {result['share_up']:.0%}\n")
    for rule, m in sorted(result["scores"].items(), key=lambda kv: kv[1]["brier"]):
        print(f"  {rule:18} Brier {m['brier']:.4f}   accuracy {m['accuracy']:.1%}")
    v = result["regression_versus"][result["rival"]]
    print(f"\nVersus {result['rival']}: skill {v['skill']:+.1%}, Brier difference "
          f"{v['brier_difference']['mean']:+.4f} {v['brier_difference']['ci95']}")
    print(f"\nEffect of a one-standard-deviation rise on the chance of {outcome} (percentage points)")
    for e in result["effects"]:
        clear = e["ci95"][0] > 0 or e["ci95"][1] < 0
        note = ("   (unclear)" if not clear else "   <- analysts seem to miss this" if e["expected_sign"] == 0
                else "" if e["points"] * e["expected_sign"] > 0 else "   <- opposite of expected")
        print(f"  {e['feature']:20} {e['points']:+5.1f}  {e['ci95']}{note}")
    print(f"\nFull results and charts: {out.relative_to(ROOT)}/")


def cmd_model(args):
    from .features import FeatureBuilder
    from .regression import BEAT_LAST_YEAR, BEAT_LAST_YEAR_TOUGH, report
    from .tasks import load_tasks, quarterly_eps
    tasks = load_tasks(Path(args.tasks))
    facts = {t: _facts(t) for t in sorted({t.ticker for t in tasks})}
    builder = FeatureBuilder(facts, {t: quarterly_eps(f, t) for t, f in facts.items()})
    result, forecasts = report(tasks, {t.task_id: builder.build(t) for t in tasks}, BEAT_LAST_YEAR, date.today())
    (DATA_DIR / "regression.json").write_text(json.dumps(forecasts))
    _publish(result, "regression", "a rise in earnings per share")
    tough, forecasts = report(tasks, {t.task_id: builder.build_tough(t) for t in tasks},
                              BEAT_LAST_YEAR_TOUGH, date.today())
    (DATA_DIR / "regression_tough.json").write_text(json.dumps(forecasts))
    (ROOT / "docs" / "regression_tough.json").write_text(json.dumps(tough, indent=2) + "\n")
    print(f"\nTougher regression, which also compares the latest EPS with the EPS to beat: "
          f"Brier {tough['scores']['regression']['brier']:.4f}")


def cmd_consensus(args):
    from .consensus import ConsensusFeatures, build_tasks, codes, load
    from .features import FeatureBuilder
    from .regression import BEAT_ANALYSTS, report
    from .tasks import quarterly_eps, save_tasks
    universe = _tickers(argparse.Namespace(tickers=None))
    if args.codes:
        print("\n".join(codes(universe)))
        return
    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"{path} not found. See 'Beating analysts' in README.md for how to get it from WRDS.")
    quarters, info = load(path, universe)
    tasks, dropped = build_tasks(quarters, date(2010, 1, 1))
    print("Your file (safe to share, no data values):")
    for k, v in {**info, "tasks": len(tasks), "left_out": dropped}.items():
        print(f"  {k:22} {v if v not in ([], {}) else 'none'}")
    if args.check:
        return
    facts = {t: _facts(t) for t in universe}
    if not any(facts.values()):
        raise SystemExit("\nNo SEC data yet. Run: uv run era download --facts-only --contact your@email")
    facts = {t: f for t, f in facts.items() if f}
    builder = ConsensusFeatures(quarters, tasks, FeatureBuilder(
        facts, {t: quarterly_eps(f, t) for t, f in facts.items()}))
    save_tasks(tasks, DATA_DIR / "consensus_tasks.jsonl")
    result, forecasts = report(tasks, {t.task_id: builder.build(t) for t in tasks}, BEAT_ANALYSTS, date.today())
    (DATA_DIR / "consensus_regression.json").write_text(json.dumps(forecasts))
    print()
    _publish(result, "consensus", "beating analysts", "consensus_")


def cmd_link(args):
    from .link import link, load_rows
    from .tasks import load_tasks
    rows, question = load_rows(RESULTS_DIR / args.name)
    if question == "analysts":
        tasks_file, forecasts_file, needs = "consensus_tasks.jsonl", "consensus_regression.json", "era consensus"
    else:
        tasks_file, forecasts_file, needs = "tasks.jsonl", "regression.json", "era model"
    if args.tough:
        if question == "analysts":
            raise SystemExit("--tough only applies to the last_year question.")
        forecasts_file = "regression_tough.json"
    if not (DATA_DIR / tasks_file).exists() or not (DATA_DIR / forecasts_file).exists():
        raise SystemExit(f"Run `uv run {needs}` first, so there is a regression to compare with.")
    result = link(rows, load_tasks(DATA_DIR / tasks_file),
                  json.loads((DATA_DIR / forecasts_file).read_text()), load_models())
    out = RESULTS_DIR / args.name / ("link_tough.json" if args.tough else "link.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    outcome = "beating analysts" if question == "analysts" else "a rise in earnings per share"
    print(f"Forecasting {outcome}: {result['tasks']} tasks over {result['quarters']} quarters the AI can't "
          f"have seen\n  ({result['left_out_may_have_seen']} left out because it might have, "
          f"{result['left_out_no_match']} without a matching result)\n")
    print(f"  It happened {result['share_yes']:.1%} of the time\n")
    for name, m in result["scores"].items():
        r = result["ranking"][name]
        print(f"  {name:20} Brier {m['brier']:.4f}   accuracy {m['accuracy']:.1%}   average forecast "
              f"{result['average_forecast'][name]:.1%}   ranking {'-' if r is None else f'{r:.3f}'}")
    print("  (ranking: 0.5 is guessing, 1 is perfect; it ignores being too gloomy or cheerful overall)")
    for key, text in (("ai_minus_regression", "AI minus regression"),
                      ("average_minus_regression", "Average minus regression")):
        d = result[key]
        print(f"\n{text}: {d['mean']:+.4f} {d['ci95']}" + (f"  ({d['warning']})" if "warning" in d else ""), end="")
    a = result["does_ai_add_anything"]
    print(f"\n\nTwo forecasts with the same regression score, but the AI's one standard deviation higher:\n"
          f"  {a['points']:+.1f} percentage points {a['ci95']}  ->  {result['verdict']}")
    fixed = result["after_recalibration"]
    if fixed:
        print(f"\nAfter correcting the AI's gloom or cheer using its earlier forecasts ({fixed['tasks']} later tasks):")
        for name, m in fixed["scores"].items():
            print(f"  {name:20} Brier {m['brier']:.4f}")
        for key, text in (("corrected_minus_regression", "Corrected AI minus regression"),
                          ("corrected_minus_past_rate", "Corrected AI minus past beat rate")):
            print(f"  {text}: {fixed[key]['mean']:+.4f} {fixed[key]['ci95']}")


def cmd_compare(args):
    from .scoring import two_by_two
    reflect = [_load_rows(d) if d else None for d in (args.same_reflect, args.diverse_reflect)]
    report = two_by_two(_load_rows(args.same), _load_rows(args.diverse), *reflect)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


def cmd_live(args):
    from datetime import timedelta

    from .experiment import run
    from .features import FeatureBuilder
    from .live import first_release_date, lock
    from .llm import LLMClient
    from .regression import PENALTY, forecast_now
    from .scoring import baselines
    from .sec import SecClient, download_ticker
    from .store import PointInTimeStore
    from .tasks import build_tasks, quarterly_eps, upcoming_task
    out = FORECASTS_DIR / args.name
    if out.exists():
        raise SystemExit(f"{args.name} is already locked. Locked forecasts are never replaced.")
    models = _models(["gpt_oss"])
    if not args.dry_run:
        _need_keys(models, ["gpt_oss"])
    client, today = _sec(args.contact), date.today()
    universe = _tickers(argparse.Namespace(tickers=None))
    print("Fetching the latest filings for 50 firms (a few minutes the first time)...")
    for t in universe:
        download_ticker(client, t, today - timedelta(days=230), log=lambda *_: None)
    facts = {t: _facts(t) for t in universe}
    histories = {t: quarterly_eps(f, t) for t, f in facts.items()}
    published = [x for h in histories.values() for x in build_tasks(h, date(2010, 1, 1), today)]
    upcoming = []
    for h in histories.values():
        t = upcoming_task(h, today) if h else None
        if t and first_release_date(client, t.ticker, t.period_end, DATA_DIR) is None:
            upcoming.append(t)
    store = PointInTimeStore()
    upcoming = _with_filings(upcoming, store)
    if not upcoming:
        raise SystemExit("No firm has an unreported quarter right now.")
    print(f"{len(upcoming)} firms haven't reported yet")
    builder = FeatureBuilder(facts, histories)
    features = {t.task_id: builder.build_tough(t) for t in [*published, *upcoming]}
    regression = forecast_now(published, upcoming, features, PENALTY)
    if args.dry_run:
        print("Everything is ready. Run it again without --dry-run to ask the AI (about $0.15) and lock.")
        return
    folder = RESULTS_DIR / f"live-{args.name}-{today}"
    folder.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(models, args.budget, folder / "llm_calls.jsonl")
    run(upcoming, [("gpt_oss", 0), ("gpt_oss", 1)], llm, store, histories, folder / "predictions.jsonl", "live",
        workers=args.workers)
    rows = _load_rows(folder)
    if len(rows) < len(upcoming) and not args.lock_partial:
        raise SystemExit(f"Only {len(rows)} of {len(upcoming)} finished, so nothing is locked yet. "
                         "Run the same command again today.")
    info = lock(rows, json.loads((folder / "run.json").read_text()), upcoming, regression,
                baselines([*published, *upcoming])["recent_base_rate"], out)
    print(f"\nLocked {info['forecasts']} forecasts (spent ${llm.spent_usd:.2f}). Now publish them, so GitHub "
          f"records the date:\n  git add forecasts\n  git commit -m \"Lock {args.name} forecasts\"\n  git push")


def cmd_live_score(args):
    from .live import first_release_date, resolve, score
    from .sec import download_facts
    from .tasks import load_tasks
    locked = sorted(p.parent for p in FORECASTS_DIR.glob("*/LOCK.json"))
    if not locked:
        raise SystemExit("Nothing is locked yet. Start with `uv run era live`.")
    client, rows, void = _sec(args.contact), [], []
    tasks = {p: load_tasks(p / "tasks.jsonl") for p in locked}
    tickers = {t.ticker for ts in tasks.values() for t in ts}
    for ticker in sorted(tickers):
        download_facts(client, ticker)
    histories = _histories(tickers)
    for p, ts in tasks.items():
        released = {t.task_id: first_release_date(client, t.ticker, t.period_end, DATA_DIR) for t in ts}
        got, late = resolve(p, histories, released)
        rows, void = rows + got, void + late
    out = score(rows) | {"void": void}
    (ROOT / "docs" / "forward_test.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{out['with_results']} of {out['forecasts']} forecasts have results"
          + (f"; {len(void)} void (made too late)" if void else ""))
    if "brier" in out:
        for k, v in out["brier"].items():
            print(f"  {k.replace('_', ' '):22} Brier {v:.4f}")
        m = out["main_blend_minus_regression"]
        print(f"  Blend minus regression {m['mean']:+.4f} {m['ci95']}\n  {out['verdict']}")


def _sec(contact):
    from .sec import SecClient
    return SecClient(f"cross-model-equity-research {contact}" if contact else None)


def cmd_publish(args):
    from .replication import publish
    from .store import PointInTimeStore
    from .tasks import load_tasks
    regression, tough = (DATA_DIR / n for n in ("regression.json", "regression_tough.json"))
    if not tough.exists():
        raise SystemExit("Run `uv run era model` first.")
    tasks = load_tasks(DATA_DIR / "tasks.jsonl")
    start = load_models()["gpt_oss"].clean_after
    eligible = {t.task_id for t in _with_filings([t for t in tasks if t.period_end > start], PointInTimeStore())}
    m = publish(RESULTS_DIR, tasks, json.loads(regression.read_text()), json.loads(tough.read_text()),
                eligible, ROOT / "docs", ROOT / "replication", ROOT)
    print(f"Published {len(m['sha256'])} files to replication/")
    for name, r in m["runs"].items():
        print(f"  {name:28} {r['forecasts']:>4} forecasts  ${r['cost_usd']:.2f}")
    from .replication import RUNS
    missing = [n for n in RUNS if n not in m["runs"]]
    if missing:
        print(f"Not found in results/, so not published: {', '.join(missing)}")
    print("Next: uv run era rebuild")


def cmd_rebuild(args):
    from .charts import debate_chart
    from .headlines import differences, to_markdown
    from .replication import rebuild, verify
    folder = ROOT / "replication"
    bad = verify(folder)
    if bad:
        raise SystemExit(f"These files don't match the manifest: {', '.join(bad)}")
    out = json.loads(json.dumps(rebuild(folder, load_models())))
    saved = folder / "headlines.json"
    if args.check:
        diff = differences(json.loads(saved.read_text(encoding="utf-8")), out)
        if diff:
            raise SystemExit("The rebuilt results differ from the published ones:\n  " + "\n  ".join(diff[:20]))
        print("Every headline number was rebuilt from the published forecasts and matches.")
        return
    saved.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    (folder / "HEADLINES.md").write_text(to_markdown(out), encoding="utf-8", newline="\n")
    if "4_robustness" in out:
        (ROOT / "docs" / "debate_by_quarter.svg").write_text(
            debate_chart(out["4_robustness"]["different_models"]), encoding="utf-8", newline="\n")
    print(to_markdown(out))


def _load_rows(run_dir) -> list[dict]:
    path = Path(run_dir) / "predictions.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


def cmd_errors(args):
    from .diversity import error_correlations
    report = error_correlations(_load_rows(args.run_dir), load_models())
    print(json.dumps(report, indent=2))
    (Path(args.run_dir) / "errors.json").write_text(json.dumps(report, indent=2))


def _print_design(names, models):
    from .diversity import design_summary
    d = design_summary(names, models)
    ws = sorted({w for row in d["grid"].values() for w in row})
    print(f"{'':8}" + "".join(f"{w or '?':>22}" for w in ws))
    for o, row in d["grid"].items():
        print(f"{o or '?':8}" + "".join(f"{', '.join(row[w]) or '-':>22}" for w in ws))
    print("balanced" if d["balanced"] else "NOT balanced")
    for p in d["problems"]:
        print(f"WARNING: {p}")
    return d


def cmd_design(args):
    d = _print_design(args.models, _models(args.models))
    for pair, how in d["pairs"].items():
        print(f"  {pair:24} {how}")


def cmd_pairs(args):
    import itertools

    from .diversity import pair_report
    from .experiment import estimate_cost, run
    from .llm import LLMClient
    from .store import PointInTimeStore
    models = _models(args.models)
    _print_design(args.models, models)
    dirs = {(a, b): RESULTS_DIR / f"{args.prefix}-{a}-{b}"
            for a, b in itertools.combinations(args.models, 2)}
    if not args.report_only:
        store = PointInTimeStore()
        tasks = _pick_tasks(args, models, args.models, store)
        hist = _histories({t.ticker for t in tasks})
        # Round 0 is shared by every pair a model is in, so it is only paid for once.
        solo = [(m, 0) for m in args.models]
        first = estimate_cost(tasks, solo, 0, models, store, hist)
        cost = first * (1 + args.rounds * (len(args.models) - 1))
        print(f"{len(dirs)} pairs, {args.rounds} rounds, roughly ${cost:.2f}, "
              f"shared budget ${args.budget:.2f}")
        if args.dry_run:
            return
        _need_keys(models, args.models)
        llm = LLMClient(models, args.budget, RESULTS_DIR / f"{args.prefix}-calls.jsonl")
        for (a, b), d in dirs.items():
            print(f"Pair {a} + {b}")
            d.mkdir(parents=True, exist_ok=True)
            llm.log_path = d / "llm_calls.jsonl"
            run(tasks, [(a, 0), (b, 0)], llm, store, hist, d / "predictions.jsonl",
                f"pair:{a}+{b}", "debate", args.rounds, workers=args.workers)
        print(f"Spent ${llm.spent_usd:.3f}")
    report = pair_report({k: _load_rows(d) for k, d in dirs.items()}, models)
    print(json.dumps(report, indent=2))
    (RESULTS_DIR / f"{args.prefix}-report.json").write_text(json.dumps(report, indent=2))


def _add_task_options(p, budget: float, limit: int = 0) -> None:
    p.add_argument("--tasks", default=str(DATA_DIR / "tasks.jsonl"))
    p.add_argument("--limit", type=int, default=limit, help="sample this many tasks, spread over quarters (0 = all)")
    p.add_argument("--workers", type=int, default=4, help="how many tasks to work on at once")
    p.add_argument("--window", choices=["all", "unseen"], default="all",
                   help="unseen: only quarters after every model's training data ends")
    p.add_argument("--budget", type=float, default=budget, help="USD cap")
    p.add_argument("--dry-run", action="store_true", help="show the plan and rough cost, call nothing")


def main(argv=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(prog="era")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("download", help="fetch SEC filings and EPS history")
    d.add_argument("--tickers", nargs="*")
    d.add_argument("--since", default="2015-01-01")
    d.add_argument("--facts-only", action="store_true", help="EPS history only (a minute, not an hour)")
    d.add_argument("--contact", help="your email, which the SEC asks for (or set SEC_USER_AGENT in .env)")
    d.set_defaults(fn=cmd_download)

    t = sub.add_parser("tasks", help="build point-in-time prediction tasks")
    t.add_argument("--tickers", nargs="*")
    t.add_argument("--start", default="2010-01-01")
    t.add_argument("--end", default=date.today().isoformat())
    t.add_argument("--upcoming", action="store_true", help="quarters that haven't been reported yet")
    t.add_argument("--out")
    t.set_defaults(fn=cmd_tasks)

    b = sub.add_parser("baselines", help="the scores a model has to beat (no API calls)")
    b.add_argument("--tasks", default=str(DATA_DIR / "tasks.jsonl"))
    b.add_argument("--since", help="only quarters ending after this date")
    b.set_defaults(fn=cmd_baselines)

    m = sub.add_parser("model", help="fit and test the regression benchmark (no API calls)")
    m.add_argument("--tasks", default=str(DATA_DIR / "tasks.jsonl"))
    m.set_defaults(fn=cmd_model)

    cs = sub.add_parser("consensus", help="can the regression tell who will beat analysts? (needs WRDS data)")
    cs.add_argument("file", nargs="?", default=str(DATA_DIR / "ibes.csv"))
    cs.add_argument("--check", action="store_true", help="only check the file")
    cs.add_argument("--codes", action="store_true", help="list the tickers to ask WRDS for")
    cs.set_defaults(fn=cmd_consensus)

    r = sub.add_parser("run", help="run setup A, B or C")
    r.add_argument("--setup", choices=["A", "B", "C"], required=True)
    r.add_argument("--models", nargs="+", default=["fake"])
    r.add_argument("--samples", type=int, default=3)
    r.add_argument("--protocol", choices=["independent", "reflect", "debate"], default="independent")
    r.add_argument("--rounds", type=int, default=2, help="revision rounds (reflect and debate)")
    r.add_argument("--question", choices=["last_year", "analysts"], default="last_year",
                   help="what to forecast: EPS above last year's, or above analysts' estimates")
    r.add_argument("--tell-base-rate", action="store_true",
                   help="with --question analysts: tell the AI that about three quarters of firms beat")
    r.add_argument("--recall", action="store_true",
                   help="closed book: no documents, ask what the model remembers")
    r.add_argument("--name", required=True)
    _add_task_options(r, 2.0)
    r.set_defaults(fn=cmd_run)

    tw = sub.add_parser("teamwork", help="does working together help, and more so for different models?")
    tw.add_argument("--same", default="gpt_oss", help="the model to use several copies of")
    tw.add_argument("--models", nargs="+", default=["gpt_oss", "llama4", "deepseek_v31", "qwen3"])
    tw.add_argument("--rounds", type=int, default=1)
    tw.add_argument("--name", default="teamwork")
    tw.add_argument("--report-only", action="store_true", help="skip running; just show the results so far")
    _add_task_options(tw, 4.0, limit=40)
    tw.set_defaults(fn=cmd_teamwork)

    rd = sub.add_parser("reading", help="is the AI reading the filings, or just doing arithmetic?")
    rd.add_argument("--model", default="gpt_oss")
    rd.add_argument("--samples", type=int, default=2, help="answers to average per version")
    rd.add_argument("--name", default="reading")
    rd.add_argument("--report-only", action="store_true", help="skip running; just show the results so far")
    _add_task_options(rd, 4.0)
    rd.set_defaults(fn=cmd_reading)

    ln = sub.add_parser("link", help="does the AI know anything the regression doesn't? (no API calls)")
    ln.add_argument("name", help="the run's --name")
    ln.add_argument("--tough", action="store_true",
                    help="compare with the regression that also sees the latest EPS next to the EPS to beat")
    ln.set_defaults(fn=cmd_link)

    s = sub.add_parser("score", help="score a run against baselines")
    s.add_argument("run_dir")
    s.add_argument("--tasks", default=str(DATA_DIR / "tasks.jsonl"))
    s.set_defaults(fn=cmd_score)

    c = sub.add_parser("compare", help="2x2: same vs different models, alone vs together")
    c.add_argument("--same", required=True, help="debate run using setup B")
    c.add_argument("--diverse", required=True, help="debate run using setup C")
    c.add_argument("--same-reflect", help="reflect run using setup B")
    c.add_argument("--diverse-reflect", help="reflect run using setup C")
    c.add_argument("--out")
    c.set_defaults(fn=cmd_compare)

    e = sub.add_parser("errors", help="do the models make the same mistakes? (no API calls)")
    e.add_argument("run_dir")
    e.set_defaults(fn=cmd_errors)

    dz = sub.add_parser("design", help="check a model line-up is balanced (no API calls)")
    dz.add_argument("--models", nargs="+", required=True)
    dz.set_defaults(fn=cmd_design)

    pr = sub.add_parser("pairs", help="debate every pair of models, then compare the pairs")
    pr.add_argument("--models", nargs="+", required=True)
    pr.add_argument("--rounds", type=int, default=2)
    pr.add_argument("--prefix", default="pair")
    pr.add_argument("--report-only", action="store_true", help="skip running; just report")
    _add_task_options(pr, 5.0)
    pr.set_defaults(fn=cmd_pairs)

    lv = sub.add_parser("live", help="forward test: lock forecasts before companies report")
    lv.add_argument("name", help="a name for the season, such as 2026q4")
    lv.add_argument("--contact", help="your email, which the SEC asks for")
    lv.add_argument("--budget", type=float, default=1.0, help="USD cap")
    lv.add_argument("--workers", type=int, default=4)
    lv.add_argument("--lock-partial", action="store_true", help="lock even if some firms couldn't be finished")
    lv.add_argument("--dry-run", action="store_true", help="get everything ready, but ask no AI and lock nothing")
    lv.set_defaults(fn=cmd_live)

    ls = sub.add_parser("live-score", help="forward test: score every season locked so far")
    ls.add_argument("--contact", help="your email, which the SEC asks for")
    ls.set_defaults(fn=cmd_live_score)

    pb = sub.add_parser("publish", help="copy the shareable results into replication/")
    pb.set_defaults(fn=cmd_publish)

    rb = sub.add_parser("rebuild", help="rebuild every headline table from replication/ (no keys, no downloads)")
    rb.add_argument("--check", action="store_true", help="only compare with the published numbers")
    rb.set_defaults(fn=cmd_rebuild)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except ValueError as err:
        raise SystemExit(f"Error: {err}")


if __name__ == "__main__":
    main()
