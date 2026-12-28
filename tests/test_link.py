import json
import math
import random
from datetime import date, timedelta

import pytest

from era.config import load_models
from era.experiment import run
from era.link import link, ranking
from era.llm import LLMClient
from era.store import PointInTimeStore
from era.tasks import Task, build_tasks, quarterly_eps

ENDS = [date(y, m, d) for y in (2024, 2025) for m, d in ((9, 30), (12, 31))] + [
    date(2025, 3, 31), date(2025, 6, 30), date(2026, 3, 31), date(2026, 6, 30)]


def _p(x):
    return 1 / (1 + math.exp(-x))


def _world(ai_knows: float, seed=3):
    """The outcome depends on numbers (seen by the regression) and text (maybe read by the AI)."""
    rng = random.Random(seed)
    tasks, reg, rows = [], {}, []
    for end in ENDS:
        for i in range(50):
            numbers, text = rng.gauss(0, 1), rng.gauss(0, 1)
            t = Task(f"F{i}-{end}-analysts", f"F{i}", end, end, 1.0, 1.0,
                     int(rng.random() < _p(numbers + text)), end + timedelta(days=30), 1.0, target="analysts")
            tasks.append(t)
            reg[t.task_id] = _p(numbers)
            rows.append({"task_id": "x", "ticker": f"F{i}", "p": _p(ai_knows * text + rng.gauss(0, 0.5)),
                         "period_end": (end - timedelta(days=5)).isoformat(),  # the firm's own quarter end
                         "members": [{"model_key": "gpt_oss"}]})
    return rows, tasks, reg


def test_detects_an_ai_that_reads_something_the_numbers_miss():
    r = link(*_world(1.0), load_models())
    assert r["tasks"] == 400 and r["does_ai_add_anything"]["ci95"][0] > 5 and "adds information" in r["verdict"]
    assert r["average_minus_regression"]["mean"] < 0


def test_an_uninformative_ai_gets_no_credit():
    r = link(*_world(0.0), load_models())
    lo, hi = r["does_ai_add_anything"]["ci95"]
    assert lo < 0 < hi and "no clear sign" in r["verdict"]


def test_results_the_model_may_have_seen_are_left_out():
    rows, tasks, reg = _world(1.0)
    for r in rows:
        r["members"] = [{"model_key": "claude"}]  # trained up to June 2026
    with pytest.raises(ValueError, match="400 left out"):
        link(rows, tasks, reg, load_models())


def test_the_analyst_question_sends_no_licensed_figures(tmp_path, facts, docs_dir):
    hist = {"FAKE": quarterly_eps(facts, "FAKE")}
    tasks = build_tasks(hist["FAKE"], date(2023, 1, 1), date(2023, 12, 31))
    llm = LLMClient(load_models(), 1.0, tmp_path / "calls.jsonl", cache_dir=tmp_path / "cache")
    out = tmp_path / "r" / "predictions.jsonl"
    run(tasks, [("fake", 0)], llm, PointInTimeStore(docs_dir), hist, out, "A", question="analysts",
        log=lambda *_: None)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert all(r["label"] is None and r["target_eps"] is None and r["question"] == "analysts" for r in rows)
    first = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])["messages"]
    assert "median Wall Street analyst estimate" in first[0]["content"]
    assert "You are not told that" in first[0]["content"] and "text of a2" in first[1]["content"]


def test_ranking_ignores_overall_pessimism():
    ys = [1, 1, 0, 1, 0]
    assert ranking([0.9, 0.8, 0.3, 0.7, 0.2], ys) == ranking([0.45, 0.4, 0.15, 0.35, 0.1], ys) == 1
    assert ranking([0.5] * 5, ys) == 0.5 and ranking([0.5], [1]) is None
