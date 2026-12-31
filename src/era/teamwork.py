"""Does working together help? The whole experiment behind one command.

Four runs on the same tasks, all starting from the same first answers:

                       second look (placebo)     debate
  copies of one model  same-reflect              same-debate
  different models     diverse-reflect           diverse-debate

Hearing from colleagues = debate minus second look. Tasks are done in small batches across all
four runs, so stopping early (or running out of budget) still leaves a fair comparison.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from .experiment import estimate_cost, run
from .scoring import two_by_two
from .stats import clusters_of, mean_ci
from .tasks import spread_order

ARMS = {"same-reflect": ("same", "reflect"), "same-debate": ("same", "debate"),
        "diverse-reflect": ("diverse", "reflect"), "diverse-debate": ("diverse", "debate")}
BATCH = 8
WORTHWHILE = 0.01  # Brier: about the size of the regression's lead over the best rule of thumb


def teams(one: str, several: list[str]) -> dict[str, list[tuple[str, int]]]:
    """Equal team sizes: otherwise a bigger team would win just by averaging more answers."""
    return {"same": [(one, i) for i in range(len(several))], "diverse": [(m, 0) for m in several]}


def total_cost(tasks, team, rounds, models, store, histories) -> float:
    """Round 0 is shared by a team's two runs, so it is paid for once."""
    return sum(estimate_cost(tasks, members, 0, models, store, histories) * (1 + 2 * rounds)
               for members in team.values())


def rows_of(folder: Path) -> list[dict]:
    path = folder / "predictions.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


def run_all(tasks, team, rounds, llm, store, histories, results: Path, name: str, workers: int, log=print) -> None:
    tasks = spread_order(tasks)
    for start in range(0, len(tasks), BATCH):
        batch = tasks[start:start + BATCH]
        wanted = {t.task_id for t in batch}
        log(f"Tasks {start + 1} to {start + len(batch)} of {len(tasks)}  (spent ${llm.spent_usd:.2f})")
        for arm, (who, protocol) in ARMS.items():
            folder = results / f"{name}-{arm}"
            folder.mkdir(parents=True, exist_ok=True)
            llm.log_path = folder / "llm_calls.jsonl"
            run(batch, team[who], llm, store, histories, folder / "predictions.jsonl",
                f"teamwork-{who}", protocol, rounds, workers=workers,
                log=lambda m: log(m) if not m.startswith("  ") or "skipped" in m else None)
            if not wanted & {r["task_id"] for r in rows_of(folder)}:
                log("Nothing in this batch worked, so stopping here. Rerun the same command to carry on.")
                return


def summarise(results: Path, name: str, regression: dict[str, float] | None) -> dict:
    return summarise_rows({arm: rows_of(results / f"{name}-{arm}") for arm in ARMS}, regression)


def summarise_rows(rows: dict[str, list[dict]], regression: dict[str, float] | None) -> dict:
    out = two_by_two(rows["same-debate"], rows["diverse-debate"], rows["same-reflect"], rows["diverse-reflect"])
    if out["n_tasks"] < 2:
        raise ValueError(f"Only {out['n_tasks']} tasks finished in all four runs, so there is nothing to compare yet.")
    done = set.intersection(*({r["task_id"] for r in v if all(x["p"] is not None for x in r["rounds"])}
                              for v in rows.values()))
    kept = [r for r in rows["diverse-debate"] if r["task_id"] in done]
    ys = [r["label"] for r in kept]
    out["share_up"] = round(statistics.fmean(ys), 3)
    if regression and all(r["task_id"] in regression for r in kept):
        theirs = [(regression[r["task_id"]] - y) ** 2 for r, y in zip(kept, ys)]
        out["regression_brier"] = round(statistics.fmean(theirs), 4)
        copies = {r["task_id"]: r for r in rows["same-debate"]}
        out["versus_regression"] = {
            name: mean_ci([(p - y) ** 2 - b for p, y, b in zip(ps, ys, theirs)], clusters_of(kept))
            for name, ps in (("one team of copies, alone", [copies[r["task_id"]]["rounds"][0]["p"] for r in kept]),
                             ("different models, after debate", [r["p"] for r in kept]))}
    answers = [m for v in rows.values() for r in v if r["task_id"] in done for x in r["rounds"] for m in x["members"]]
    out["answers"] = {"total": len(answers), "unreadable": sum(not m["parse_ok"] for m in answers),
                      "cut_off": sum(m.get("finish_reason") == "length" for m in answers)}
    out["each_model_alone"] = {}
    for i, m in enumerate(kept[0]["rounds"][0]["members"]):
        pairs = [(r["rounds"][0]["members"][i]["probability"], y) for r, y in zip(kept, ys)
                 if r["rounds"][0]["members"][i]["parse_ok"]]
        if pairs:
            out["each_model_alone"][m["model_key"]] = {
                "n": len(pairs), "brier": round(statistics.fmean((p - y) ** 2 for p, y in pairs), 4),
                "average_forecast": round(statistics.fmean(p for p, _ in pairs), 3)}
    return out


def tasks_needed(effect: dict) -> int:
    """Roughly how many tasks would usually reveal an effect of WORTHWHILE, if one exists."""
    return math.ceil(effect["n"] * (effect["detectable"] / WORTHWHILE) ** 2)


def describe(out: dict, one: str, several: list[str]) -> str:
    b = out["brier"]
    lines = [f"{out['n_tasks']} tasks finished in all four runs; EPS rose in {out['share_up']:.0%}", "",
             "Brier score (lower is better)", f"  {'':32}{'alone':>10}{'second look':>14}{'debate':>10}",
             f"  {f'{len(several)} copies of {one}':32}{b['same_alone']:>10.4f}{b['same_reflect']:>14.4f}{b['same_together']:>10.4f}",
             f"  {f'{len(several)} different models':32}{b['diverse_alone']:>10.4f}{b['diverse_reflect']:>14.4f}{b['diverse_together']:>10.4f}"]
    if "regression_brier" in out:
        lines.append(f"  {'the regression, for comparison':32}{out['regression_brier']:>10.4f}")
    lines += ["", "Each model on its own"]
    lines += [f"  {k:16} Brier {v['brier']:.4f}   average forecast {v['average_forecast']:.0%}"
              for k, v in out["each_model_alone"].items()]
    lines += ["", "Effects (negative = better forecasts)"]
    for key, text in (("effect_of_hearing_colleagues_same_model", "Hearing from copies of itself"),
                      ("effect_of_hearing_colleagues_diverse_models", "Hearing from different models"),
                      ("interaction_diversity_x_colleagues", "Extra benefit from being different"),
                      ("effect_of_diversity_alone", "Mixing models without any discussion")):
        e = out[key]
        lo, hi = e["ci95"]
        lines.append(f"  {text:38}{e['mean']:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                     + ("helps" if hi < 0 else "hurts" if lo > 0 else "unclear"))
    if "versus_regression" in out:
        lines += ["", "Compared with the regression (negative = the AI is better)"]
        for text, e in out["versus_regression"].items():
            lo, hi = e["ci95"]
            lines.append(f"  {text:38}{e['mean']:+.4f}  [{lo:+.4f}, {hi:+.4f}]  "
                         + ("AI better" if hi < 0 else "regression better" if lo > 0 else "unclear"))
    a = out["answers"]
    lines += ["", f"Of {a['total']:,} answers, {a['unreadable']} couldn't be read and {a['cut_off']} were cut off."]
    main = out["effect_of_hearing_colleagues_diverse_models"]
    lines += ["", f"This sample would usually only reveal an effect of {main['detectable']:.3f} or bigger. To reveal "
                  f"{WORTHWHILE}, you'd need roughly {tasks_needed(main):,} tasks."]
    if "warning" in main:
        lines.append(f"Note: {main['warning']}.")
    return "\n".join(lines)
