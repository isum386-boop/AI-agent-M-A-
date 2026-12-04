import json
from datetime import date

import pytest

from era.agents import parse_probability
from era.config import load_models
from era.experiment import make_setup, run
from era.llm import BudgetExceeded, LLMClient
from era.scoring import baselines, brier, score
from era.sec import extract_mda, html_to_text
from era.store import PointInTimeStore
from era.tasks import build_tasks, eps_known_as_of, quarterly_eps


def test_quarterly_eps_keeps_first_reported_and_drops_ytd(facts):
    h = quarterly_eps(facts, "FAKE")
    assert len(h) == 6
    q1 = next(o for o in h if o.period_end == date(2022, 3, 31))
    assert q1.eps == 1.00  # not the 9.99 restatement


def test_tasks_labels_and_no_leakage(facts):
    tasks = build_tasks(quarterly_eps(facts, "FAKE"), date(2023, 1, 1), date(2023, 12, 31))
    assert [(t.period_end.month, t.label) for t in tasks] == [(3, 1), (6, 0), (9, 1)]
    for t in tasks:
        assert t.reported_on > t.as_of


def test_eps_history_is_point_in_time(facts):
    known = eps_known_as_of(quarterly_eps(facts, "FAKE"), date(2023, 3, 31))
    assert max(o.period_end for o in known) == date(2022, 9, 30)


def test_store_only_returns_past_documents(docs_dir):
    docs = PointInTimeStore(docs_dir).documents("FAKE", date(2023, 3, 31))
    assert [d.doc_id for d in docs] == ["a2", "a1"]  # newest first; a3, a4 hidden


def test_parse_probability_variants():
    assert parse_probability('{"probability_up": 0.62, "rationale": "x"}')[0] == 0.62
    assert parse_probability('Sure! ```json\n{"probability_up": 1.0}\n```')[0] == 0.99
    assert parse_probability('probability_up: 0.3')[0] == 0.3
    assert parse_probability("no idea")[0] is None


def test_setups():
    assert make_setup("A", ["claude"]) == [("claude", 0)]
    assert make_setup("B", ["claude"], 3) == [("claude", 0), ("claude", 1), ("claude", 2)]
    assert make_setup("C", ["claude", "gpt", "deepseek"]) == [("claude", 0), ("gpt", 0), ("deepseek", 0)]
    with pytest.raises(ValueError):
        make_setup("C", ["claude"])


def test_end_to_end_with_fake_models(tmp_path, facts, docs_dir):
    models = load_models()
    hist = {"FAKE": quarterly_eps(facts, "FAKE")}
    tasks = build_tasks(hist["FAKE"], date(2023, 1, 1), date(2023, 12, 31))
    llm = LLMClient(models, 1.0, tmp_path / "calls.jsonl", cache_dir=tmp_path / "cache")
    out = tmp_path / "preds.jsonl"
    n = run(tasks, make_setup("B", ["fake"], 3), llm, PointInTimeStore(docs_dir), hist, out, "B",
            log=lambda *_: None)
    assert n == 3
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert all(0 < r["p"] < 1 and len(r["members"]) == 3 for r in rows)
    assert run(tasks, make_setup("B", ["fake"], 3), llm, PointInTimeStore(docs_dir), hist, out,
               "B", log=lambda *_: None) == 0  # resumes, no duplicate work
    rep = score(rows, tasks, models)
    assert rep["setup"]["n"] == 3 and "firm_base_rate" in rep["baselines"]
    # context sent to the model never contains future documents
    calls = [json.loads(l) for l in (tmp_path / "calls.jsonl").read_text().splitlines()]
    q1_calls = [c for c in calls if "Today's date is 2023-03-31" in c["messages"][0]["content"]]
    assert q1_calls
    for c in q1_calls:
        ctx = c["messages"][-1]["content"]
        assert "text of a2" in ctx                                  # past: visible
        assert "text of a3" not in ctx and "text of a4" not in ctx  # same day / future: hidden


def test_budget_guard(tmp_path):
    models = load_models()
    llm = LLMClient(models, 0.0, tmp_path / "c.jsonl", cache_dir=tmp_path / "cache")
    with pytest.raises(BudgetExceeded):
        llm.complete("fake", [{"role": "user", "content": "hi"}])


def test_unpriced_real_model_refused(tmp_path):
    llm = LLMClient(load_models(), 5.0, tmp_path / "c.jsonl", cache_dir=tmp_path / "cache")
    with pytest.raises(ValueError, match="prices"):
        llm.complete("gpt", [{"role": "user", "content": "hi"}])


def test_baselines_use_only_reported_outcomes(facts):
    tasks = build_tasks(quarterly_eps(facts, "FAKE"), date(2023, 1, 1), date(2023, 12, 31))
    b = baselines(tasks)["firm_base_rate"]
    assert b[tasks[0].task_id] == 0.5  # nothing reported yet
    assert brier([1.0, 0.0], [1, 0]) == 0.0


def test_mda_extraction_skips_table_of_contents():
    html = ("<p>Item 2. Management's Discussion and Analysis ... 12</p>"
            "<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk ... 20</p>"
            "<ix:header>junk</ix:header>"
            "<p>Item 2. Management’s Discussion and Analysis</p><p>" + "Revenue grew. " * 300 + "</p>"
            "<p>Item 3. Quantitative and Qualitative Disclosures About Market Risk</p>")
    boiler = "<p>See Management’s Discussion and Analysis for details.</p>"
    mda = extract_mda(html_to_text(boiler + html))
    assert mda.startswith("Item 2. Management’s") and "Revenue grew" in mda and "junk" not in mda
