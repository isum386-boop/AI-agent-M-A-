import json
import math
import random
import re
from datetime import date, timedelta

import pytest

from era.agents import AnalystAgent, build_context, words_only
from era.config import ModelSpec
from era.llm import LLMClient
from era.reading import describe, run_all, summarise
from era.store import PointInTimeStore
from era.tasks import Task, build_tasks, quarterly_eps


def test_words_only_keeps_direction_and_drops_size():
    text = ("Sales rose 12% to $4.1 billion, a record for the company in 2025.\n"
            "Diluted EPS $2.70 $1.30 108 %\nOverview\n"
            "We expect a loss of $(0.45) per share because of weaker demand.")
    out = words_only(text)
    assert not re.search(r"\d", out) and "Diluted EPS" not in out  # the table row is gone
    assert "Sales rose [number] to [number] billion, a record" in out and "weaker demand" in out


@pytest.fixture
def lab(tmp_path, facts, docs_dir):
    (docs_dir / "FAKE" / "a1.txt").write_text("Sales rose 12% to $4.1 billion on very strong demand for products.")
    hist = {"FAKE": quarterly_eps(facts, "FAKE")}
    return build_tasks(hist["FAKE"], date(2023, 1, 1), date(2023, 12, 31)), hist, PointInTimeStore(docs_dir), tmp_path


def test_each_version_shows_only_what_it_should(lab):
    tasks, hist, store, _ = lab
    t = tasks[0]
    seen = {v: AnalystAgent("m").base_messages(build_context(store, t, hist["FAKE"], view=v), t, view=v)
            for v in ("numbers", "words", "everything")}
    text = {v: m[0]["content"] + m[1]["content"] for v, m in seen.items()}
    assert "1.20" in text["numbers"] and "(1.00)" in text["numbers"] and "strong demand" not in text["numbers"]
    assert "strong demand" in text["words"] and "figure withheld" in text["words"]
    assert not re.search(r"\d", seen["words"][1]["content"]) and "EPS history" not in text["words"]
    assert "1.20" in text["everything"] and "rose 12% to $4.1 billion" in text["everything"]


def test_everything_is_the_same_prompt_as_the_other_experiments(lab):
    """So answers already paid for in the teamwork test are reused."""
    tasks, hist, store, _ = lab
    a = AnalystAgent("m")
    assert (a.base_messages(build_context(store, tasks[0], hist["FAKE"]), tasks[0])
            == a.base_messages(build_context(store, tasks[0], hist["FAKE"], view="everything"), tasks[0], view="everything"))


def test_run_covers_all_three_versions(lab):
    tasks, hist, store, tmp = lab
    llm = LLMClient({"m": ModelSpec("m", "fake-m", date(2020, 1, 1), 0, 0)}, 1.0, tmp / "l", cache_dir=tmp / "c")
    run_all(tasks, [("m", 0), ("m", 1)], llm, store, hist, tmp, "r", 2, log=lambda *_: None)
    for v in ("numbers", "words", "everything"):
        rows = [json.loads(l) for l in (tmp / f"r-{v}" / "predictions.jsonl").read_text().splitlines()]
        assert len(rows) == 3 and all(r["view"] == v and len(r["members"]) == 2 for r in rows)
    with pytest.raises(ValueError, match="At least 30"):
        summarise(tmp, "r", tasks, {t.task_id: 0.5 for t in tasks})


def _world(tmp, reads: float, seed: int = 5):
    """The outcome depends on numbers and on words. `reads` is how well the AI uses words."""
    rng, tasks, tough = random.Random(seed), [], {}
    p = lambda x: 1 / (1 + math.exp(-x))
    rows = {v: [] for v in ("numbers", "words", "everything")}
    for q in range(10):
        end = date(2024 + (q + 2) // 4, (3, 6, 9, 12)[(q + 2) % 4], (31, 30, 30, 31)[(q + 2) % 4])
        for i in range(45):
            num, word = rng.gauss(0, 1), rng.gauss(0, 1)
            t = Task(f"F{i}-{end}", f"F{i}", end, end, 1.0, 1.0, int(rng.random() < p(num + word)),
                     end + timedelta(days=30), 1.0)
            tasks.append(t)
            tough[t.task_id] = p(num)
            noise = lambda: rng.gauss(0, 0.4)
            for v, x in (("numbers", num + noise()), ("words", reads * word + noise()),
                         ("everything", num + reads * word + noise())):
                rows[v].append({"task_id": t.task_id, "ticker": t.ticker, "quarter": f"q{q}", "p": p(x),
                                "members": [{"parse_ok": True}]})
    for v, r in rows.items():
        (tmp / f"w-{v}").mkdir()
        (tmp / f"w-{v}" / "predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    return summarise(tmp, "w", tasks, tough)


def test_finds_a_model_that_reads(tmp_path):
    out = _world(tmp_path, reads=1.0)
    assert out["question_1_do_words_alone_add"]["answer"] == "yes"
    assert out["question_2_do_filings_help"]["mean"] < 0
    assert 100 < out["everything_adds_on_new_quarters"]["n"] < out["tasks"] == 450
    assert "YES" in describe(out)


def test_finds_a_model_that_only_does_arithmetic(tmp_path):
    out = _world(tmp_path, reads=0.0)
    assert out["question_1_do_words_alone_add"]["answer"] == "no" == out["question_2_do_filings_help"]["answer"]
