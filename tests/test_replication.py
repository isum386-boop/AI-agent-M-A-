import json
import math
import random
from datetime import date, timedelta

import pytest

from era.charts import debate_chart
from era.config import ROOT, load_models
from era.headlines import differences, to_markdown
from era.replication import first_finished, load_answers, load_tasks_csv, publish, rebuild, verify
from era.tasks import Task, quarter_of
from era.teamwork import ARMS, summarise

TEAM = ("gpt_oss", "llama4", "deepseek_v31", "qwen3")


def _p(x):
    return 1 / (1 + math.exp(-x))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Invented results in exactly the files the experiments leave behind."""
    tmp, rng = tmp_path_factory.mktemp("w"), random.Random(0)
    results, docs, out = tmp / "results", tmp / "docs", tmp / "replication"
    docs.mkdir()
    (docs / "consensus.json").write_text(json.dumps({"scores": {"regression": {"brier": .14, "accuracy": .8}}}))
    tasks, reg, tough, ends = [], {}, {}, [date(2024, 9, 30), date(2025, 9, 30), date(2025, 12, 31), date(2026, 3, 31), date(2026, 6, 30)]
    truth = {}
    for end in ends:
        for i in range(30):
            x = rng.gauss(0, 1)
            t = Task(f"F{i}-{end}", f"F{i}", end, end, 1.234, 1.1, int(rng.random() < _p(x)), end + timedelta(days=30), 1.1)
            tasks.append(t)
            truth[t.task_id] = x
            reg[t.task_id], tough[t.task_id] = _p(x + rng.gauss(0, 1.2)), _p(x + rng.gauss(0, 0.8))

    def member(m, s, x):
        return {"model_key": m, "sample_idx": s, "probability": round(_p(x + rng.gauss(0, .6)), 3), "parse_ok": True,
                "finish_reason": "stop", "rationale": "SECRET REASONING"}

    def write(name, chosen, members, rounds, labelled=True):
        folder = results / name
        folder.mkdir(parents=True)
        rows = []
        for n, t in enumerate(chosen):
            rs = []
            for _ in range(rounds):
                ms = [member(m, s, truth[t.task_id]) for m, s in members]
                ps = [m["probability"] for m in ms]
                rs.append({"p": sum(ps) / len(ps), "dispersion": 0.1, "members": ms})
            rows.append({"task_id": t.task_id, "ticker": t.ticker, "quarter": quarter_of(t.period_end),
                         "period_end": str(t.period_end), "made_at": f"2026-12-{10 + n // 40:02d}T10:00:{n % 60:02d}+00:00",
                         "label": t.label if labelled else None, **rs[-1], **({"rounds": rs} if rounds > 1 else {})})
        (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "run.json").write_text(json.dumps({"members": members}))
        (folder / "llm_calls.jsonl").write_text(json.dumps(
            {"cached": False, "cost_usd": 0.5, "input_tokens": 10, "output_tokens": 2, "model_key": "gpt_oss",
             "host": "DeepInfra", "messages": "FILING TEXT"}) + "\n")
    late = [t for t in tasks if t.period_end > date(2025, 6, 30)]
    rng.shuffle(late)
    for arm in ARMS:
        members = [("gpt_oss", i) for i in range(4)] if arm.startswith("same") else [(m, 0) for m in TEAM]
        write(f"teamwork-{arm}", late, members, 2)
    for v in ("numbers", "words", "everything"):
        write(f"reading-{v}", tasks[:-7], [("gpt_oss", 0), ("gpt_oss", 1)], 1)
    write("ai-told", tasks, [("gpt_oss", 0)], 1, labelled=False)
    manifest = publish(results, tasks, reg, tough, {t.task_id for t in tasks}, docs, out, tmp)
    return tmp, results, out, tasks, reg, manifest


def test_rebuild_matches_the_original_analysis(world):
    tmp, results, out, tasks, reg, _ = world
    rebuilt = rebuild(out, load_models())
    assert differences(json.loads(json.dumps(summarise(results, "teamwork", reg))),
                       json.loads(json.dumps(rebuilt["4_teamwork"]))) == []
    assert rebuilt["6_reading"]["tasks"] == 143


def test_nothing_private_or_licensed_is_published(world):
    _, _, out, _, _, manifest = world
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert "SECRET REASONING" not in everything and "FILING TEXT" not in everything
    assert all(r["label"] is None for r in load_answers(out, "ai-told"))
    assert manifest["runs"]["ai-told"]["served_by"] == {"gpt_oss": {"DeepInfra": 1}}


def test_tampering_is_noticed_but_windows_line_endings_are_fine(world):
    _, _, out, _, _, _ = world
    f = out / "forecasts" / "ai-told.csv"
    original = f.read_bytes()
    f.write_bytes(original.replace(b"\n", b"\r\n"))
    assert verify(out) == [] and len(load_answers(out, "ai-told")) == 150
    f.write_bytes(original.replace(b"0.", b"0.9", 1))
    assert verify(out) == ["forecasts/ai-told.csv"]
    f.write_bytes(original)


def test_robustness_slices_add_up(world):
    _, _, out, _, _, _ = world
    r = rebuild(out, load_models())
    d = r["4_robustness"]["different_models"]
    assert d["all"]["mean"] == r["4_teamwork"]["effect_of_hearing_colleagues_diverse_models"]["mean"]
    assert (d["pilot_only"]["n"], d["without_pilot"]["n"], d["all"]["n"]) == (40, 80, 120)
    assert sum(q["n"] for q in d["by_quarter"]) == 120 and all(q["n"] == 90 for q in d["leaving_out"])
    by_hand = sum(q["mean"] * q["n"] for q in d["by_quarter"]) / 120
    assert by_hand == pytest.approx(d["all"]["mean"], abs=2e-4)
    m = r["6_missing_cases"]
    assert (m["included"]["n"], m["left_out"]["n"]) == (143, 7)
    assert sum(q["left_out"] for q in m["by_quarter"]) == 7 == sum(f["left_out"] for f in m["firms_with_cases_left_out"])


def test_first_finished_needs_every_version():
    def run(times):
        return [{"task_id": i, "p": 0.5, "made_at": t} for i, t in times.items()]
    assert first_finished([run({"a": "1", "b": "2", "c": "3"}), run({"a": "9", "b": "2"})], 1) == {"b"}


def test_tables_and_chart_are_written(world):
    import xml.dom.minidom
    _, _, out, _, _, _ = world
    r = rebuild(out, load_models())
    md = to_markdown(r)
    for text in ("## 4. EPS against last year: teamwork (120 tasks)", "**Without the pilot**", "Without 2025Q3", "Left out"):
        assert text in md
    xml.dom.minidom.parseString(debate_chart(r["4_robustness"]["different_models"]))


def test_the_published_results_rebuild():
    """The real files in this repository, on every push."""
    folder = ROOT / "replication"
    assert verify(folder) == []
    saved = json.loads((folder / "headlines.json").read_text(encoding="utf-8"))
    assert differences(saved, json.loads(json.dumps(rebuild(folder, load_models())))) == []


def test_published_tasks_keep_the_regression_result():
    tasks, forecasts, _ = load_tasks_csv(ROOT / "replication")
    test = [t for t in tasks if t.period_end > date(2017, 12, 31)]
    brier = sum((forecasts["regression"][t.task_id] - t.label) ** 2 for t in test) / len(test)
    assert len(test) == 1716 and brier == pytest.approx(0.203, abs=5e-4)
