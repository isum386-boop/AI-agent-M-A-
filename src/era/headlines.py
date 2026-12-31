"""Write the rebuilt numbers out as tables, and check them against the published ones."""
from __future__ import annotations

RULE_NAMES = {"regression": "Regression", "tougher_regression": "Tougher regression",
              "persistence": "Persistence: a rise tends to follow a rise",
              "firm_base_rate": "The firm's own record", "recent_base_rate": "All firms' past year"}
VERSION_NAMES = {"everything": "Everything", "numbers": "Numbers only", "words": "Words only",
                 "tougher regression": "Tougher regression", "past share of rises": "Past share of rises"}


def _ci(e: dict, digits: int = 4) -> str:
    x = e.get("mean", e.get("points"))
    if x is None or not e.get("ci95"):
        return f"too few ({e.get('n', 0)})"
    if "points" in e:
        return f"{x:+.1f} ({e['ci95'][0]:.1f} to {e['ci95'][1]:.1f})"
    return f"{x:+.{digits}f} ({e['ci95'][0]:+.{digits}f} to {e['ci95'][1]:+.{digits}f})"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _slices(title: str, s: dict, unit: str) -> list[str]:
    rows = [["**Everything**", s["all"]["n"], _ci(s["all"])]]
    if "without_pilot" in s:
        rows += [["Pilot only (first 40)", s["pilot_only"]["n"], _ci(s["pilot_only"])],
                 ["**Without the pilot**", s["without_pilot"]["n"], _ci(s["without_pilot"])]]
    rows += [[f"Without {x['quarter']}", x["n"], _ci(x)] for x in s["leaving_out"]]
    out = [f"**{title}**", "", *_table(["Forecasts used", "Tasks", unit], rows)]
    if "by_quarter" in s:
        out += _table(["Quarter on its own", "Tasks", "Average effect"],
                      [[x["quarter"], x["n"], f"{x['mean']:+.4f}"] for x in s["by_quarter"]])
    return out


def to_markdown(out: dict) -> str:
    md = ["# Headline results, rebuilt from the published forecasts", "",
          "Made by `uv run era rebuild`. Don't edit by hand. Lower Brier scores are better; brackets are 95% "
          "intervals clustered by firm and quarter.", ""]
    r = out["1_last_year_regression"]
    md += ["## 1. EPS against last year: the regressions", "",
           *_table(["Forecast", "Brier", "Accuracy"], [[RULE_NAMES[k], f"{v['brier']:.4f}", f"{v['accuracy']:.1%}"]
                                                       for k, v in sorted(r["scores"].items(), key=lambda kv: kv[1]["brier"])]),
           f"Regression minus persistence: {_ci(r['regression_minus_persistence'])}  ",
           f"Tougher regression minus regression: {_ci(r['tougher_minus_regression'])}", ""]
    if "2_analyst_regression" in out:
        a = out["2_analyst_regression"]
        md += ["## 2. EPS against analysts: the regression (averages only)", "",
               *_table(["Forecast", "Brier", "Accuracy"], [
                   [{"persistence": "Persistence: a beat tends to follow a beat"}.get(k) or RULE_NAMES.get(k, "Coin flip"), f"{v['brier']:.4f}", f"{v['accuracy']:.1%}"]
                   for k, v in sorted(a["scores"].items(), key=lambda kv: kv[1]["brier"])])]
    for key, title in (("3_ai-analysts-2", "gpt-oss"), ("3_ai-told", "gpt-oss, told how often firms beat")):
        if key in out:
            a = out[key]
            md += [f"## 3. EPS against analysts: {title} (averages only)", "",
                   *_table(["Forecast", "Brier"], [[k, f"{v['brier']:.4f}"] for k, v in a["scores"].items()]),
                   f"Points the AI adds to the regression: {_ci(a['does_ai_add_anything'])}", ""]
    if "4_teamwork" in out:
        t, b = out["4_teamwork"], out["4_teamwork"]["brier"]
        md += [f"## 4. EPS against last year: teamwork ({t['n_tasks']} tasks)", "",
               *_table(["Brier", "Alone", "Second look", "Debate"], [
                   ["Four copies", *(f"{b[k]:.4f}" for k in ("same_alone", "same_reflect", "same_together"))],
                   ["Four different models", *(f"{b[k]:.4f}" for k in ("diverse_alone", "diverse_reflect", "diverse_together"))]]),
               f"Hearing from different models: {_ci(t['effect_of_hearing_colleagues_diverse_models'])}  ",
               f"Hearing from copies: {_ci(t['effect_of_hearing_colleagues_same_model'])}  ",
               f"Extra benefit from being different: {_ci(t['interaction_diversity_x_colleagues'])}", "",
               "### Does result 4 hang on the pilot, or on one quarter?", "",
               *_slices("Debate minus second look, different models", out["4_robustness"]["different_models"], "Effect"),
               *_slices("Extra benefit from being different", out["4_robustness"]["extra_benefit_of_being_different"], "Effect"),
               "## 5. EPS against last year: AI against the regressions", "",
               *_table(["Compared with", "AI Brier", "Regression Brier", "Points the AI adds"], [
                   [n, f"{x['scores']['AI']['brier']:.4f}", f"{x['scores']['regression']['brier']:.4f}",
                    _ci(x["does_ai_add_anything"])]
                   for n, x in (("Regression", out["5_against_regression"]),
                                ("Tougher regression", out["5_against_tougher_regression"]))])]
    if "6_reading" in out:
        x = out["6_reading"]
        md += [f"## 6. EPS against last year: reading or arithmetic ({x['tasks']} tasks)", "",
               *_table(["What the AI saw", "Brier", "Ranking"], [[VERSION_NAMES[k], f"{v['brier']:.4f}", f"{v['ranking']:.3f}"]
                                                                  for k, v in x["versions"].items()]),
               f"1. Points that words alone add: {_ci(x['question_1_do_words_alone_add'])}, "
               f"**{x['question_1_do_words_alone_add']['answer']}**  ",
               f"2. Everything minus numbers: {_ci(x['question_2_do_filings_help'])}, "
               f"**{x['question_2_do_filings_help']['answer']}**", "",
               "### Does result 6 hang on one quarter?", "",
               *_slices("Points that words alone add", out["6_robustness"]["words_alone_add"], "Points"),
               *_slices("Everything minus numbers", out["6_robustness"]["filings_improve_forecasts"], "Effect")]
        m = out["6_missing_cases"]
        md += ["### Were the cases missing from the first published result different?", "",
               *_table(["", "Tasks", "EPS rose", "Tougher regression's Brier"], [
                   [n, g["n"], f"{g['share_up']:.0%}" if "share_up" in g else "-", f"{g['regression_brier']:.4f}" if "share_up" in g else "-"]
                   for n, g in (("Included", m["included"]), ("Left out", m["left_out"]))]),
               *_table(["Quarter", "Included", "Left out", "Share left out"],
                       [[q["key"], q["included"], q["left_out"], f"{q['share_left_out']:.0%}"] for q in m["by_quarter"]])]
        if m["firms_with_cases_left_out"]:
            md += _table(["Firm", "Included", "Left out"],
                         [[f["key"], f["included"], f["left_out"]] for f in m["firms_with_cases_left_out"]])
    return "\n".join(md).rstrip() + "\n"


def differences(old, new, path: str = "") -> list[str]:
    """Where two sets of results disagree by more than rounding in the last printed digit."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [d for k in sorted(old.keys() | new.keys())
                for d in ([f"{path}/{k}: only in one"] if (k in old) != (k in new) else differences(old[k], new[k], f"{path}/{k}"))]
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: {len(old)} against {len(new)} entries"]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, f"{path}[{i}]")]
    if isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        return [] if abs(old - new) <= (0.11 if abs(old) >= 1 else 0.0011) else [f"{path}: {old} against {new}"]
    return [] if old == new else [f"{path}: {old!r} against {new!r}"]
