import json
import threading
import time
from datetime import date

import pytest

from era.config import ModelSpec, load_models
from era.experiment import run
from era.llm import LLMClient
from era.store import PointInTimeStore
from era.tasks import Task, build_tasks, quarterly_eps
from era.teamwork import ARMS, describe, rows_of, run_all, summarise, tasks_needed, teams

QUIET = dict(log=lambda *_: None)
MODELS = {k: ModelSpec(k, f"fake-{k}", date(2020, 1, 1), 0, 0) for k in "abcd"}


@pytest.fixture
def lab(tmp_path, facts, docs_dir):
    hist = {"FAKE": quarterly_eps(facts, "FAKE")}
    tasks = build_tasks(hist["FAKE"], date(2023, 1, 1), date(2023, 12, 31))
    llm = LLMClient(MODELS, 1.0, tmp_path / "calls.jsonl", cache_dir=tmp_path / "cache")
    return tasks, llm, PointInTimeStore(docs_dir), hist, tmp_path


def _answer(p):
    return json.dumps({"probability_up": p, "rationale": "r"})


def test_whole_experiment_and_equal_team_sizes(lab):
    tasks, llm, store, hist, tmp = lab
    team = teams("a", list("abcd"))
    assert len(team["same"]) == len(team["diverse"]) == 4
    # Only hearing from colleagues moves anyone, and only different models learn from it.
    def reply(messages, sample, model):
        heard = "Analyst A" in messages[-1]["content"]
        up = "2023-06-30" not in messages[0]["content"]  # the one quarter EPS fell
        return _answer((0.8 if up else 0.2) if heard and model != "fake-a" else 0.5)
    llm.fake_responder = reply
    run_all(tasks, team, 1, llm, store, hist, tmp, "t", 4, **QUIET)
    out = summarise(tmp, "t", {t.task_id: 0.6 for t in tasks})
    assert out["n_tasks"] == 3 and set(out["each_model_alone"]) == set("abcd")
    assert out["effect_of_hearing_colleagues_same_model"]["mean"] == 0
    assert out["effect_of_hearing_colleagues_diverse_models"]["mean"] < -0.1
    text = describe(out, "a", list("abcd"))
    assert out["answers"] == {"total": 3 * 4 * 2 * 4, "unreadable": 0, "cut_off": 0}
    assert out["versus_regression"]["different models, after debate"]["mean"] < 0
    assert "Hearing from different models" in text and "the regression, for comparison" in text


def test_first_answers_are_shared_and_paid_for_once(lab):
    tasks, llm, store, hist, tmp = lab
    run_all(tasks, teams("a", list("abcd")), 1, llm, store, hist, tmp, "t", 1, **QUIET)
    calls = [json.loads(l) for arm in ARMS for l in (tmp / f"t-{arm}" / "llm_calls.jsonl").read_text().splitlines()]
    # Model "a" is in both teams: its first answer and its solo second look are only asked once.
    assert sum(not c["cached"] for c in calls) == 3 * (4 * 6 - 2)
    rows = {arm: rows_of(tmp / f"t-{arm}") for arm in ARMS}
    assert [r["rounds"][0]["p"] for r in rows["diverse-debate"]] == [r["rounds"][0]["p"] for r in rows["diverse-reflect"]]


def test_rerunning_carries_on_and_a_dead_service_stops_early(lab):
    tasks, llm, store, hist, tmp = lab
    team = teams("a", list("abcd"))
    run_all(tasks[:1], team, 1, llm, store, hist, tmp, "t", 2, **QUIET)
    run_all(tasks, team, 1, llm, store, hist, tmp, "t", 2, **QUIET)
    assert all(len(rows_of(tmp / f"t-{arm}")) == 3 for arm in ARMS)

    def down(*_):
        raise ConnectionError("down")
    llm.fake_responder, log = down, []
    llm.cache_dir = tmp / "empty"
    llm.cache_dir.mkdir()
    run_all(tasks, team, 1, llm, store, hist, tmp, "u", 2, log=log.append)
    assert "Rerun the same command" in log[-1] and not (tmp / "u-same-debate").exists()


def test_tasks_run_in_parallel_and_are_all_saved_once(lab):
    tasks, llm, store, hist, tmp = lab
    many = [Task(**{**t.__dict__, "task_id": f"{t.task_id}-{i}"}) for i in range(4) for t in tasks]
    busy, peak, lock = [0], [0], threading.Lock()

    def slow(messages, sample, model):
        with lock:
            busy[0] += 1
            peak[0] = max(peak[0], busy[0])
        time.sleep(0.02)
        with lock:
            busy[0] -= 1
        return _answer(0.6)
    llm.fake_responder = slow
    llm.cache_dir = tmp / "none" / "x"  # never created, so nothing is reused
    llm.cache_dir.mkdir(parents=True)
    out = tmp / "p" / "predictions.jsonl"
    # the same three prompts repeat, so vary the sample to avoid the cache
    assert run(many, [("a", 0), ("a", 1)], llm, store, hist, out, "B", workers=4, **QUIET) == 12
    ids = [json.loads(l)["task_id"] for l in out.read_text().splitlines()]
    assert sorted(ids) == sorted(t.task_id for t in many) and peak[0] >= 4


def test_tasks_needed_scales_with_the_square():
    assert tasks_needed({"n": 40, "detectable": 0.04}) == 640


def test_lineup_is_same_age_us_hosted_and_split_by_country():
    m = load_models()
    line = [m[k] for k in ("gpt_oss", "llama4", "deepseek_v31", "qwen3")]
    dates = [x.released for x in line]
    assert (max(dates) - min(dates)).days < 150 and max(x.clean_after for x in line) == date(2025, 6, 30)
    assert sorted(x.origin for x in line) == ["CN", "CN", "US", "US"] and len({x.lab for x in line}) == 4
    assert all(x.priced and x.params["extra_body"]["provider"]["only"] for x in line)
