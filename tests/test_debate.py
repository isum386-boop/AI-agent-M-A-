import json
import re
from datetime import date

import pytest

from era.config import load_models
from era.experiment import make_setup, run
from era.llm import LLMClient
from era.scoring import score, score_debate, two_by_two
from era.store import PointInTimeStore
from era.tasks import build_tasks, quarterly_eps

QUIET = dict(log=lambda *_: None)


@pytest.fixture
def setup(tmp_path, facts, docs_dir):
    hist = {"FAKE": quarterly_eps(facts, "FAKE")}
    tasks = build_tasks(hist["FAKE"], date(2023, 1, 1), date(2023, 12, 31))
    llm = LLMClient(load_models(), 1.0, tmp_path / "calls.jsonl", cache_dir=tmp_path / "cache")
    return dict(tasks=tasks, llm=llm, store=PointInTimeStore(docs_dir), histories=hist), tmp_path


def _rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l]


def _go(setup, name, members, tasks=None, **kw):
    s, tmp = setup
    out = tmp / name / "predictions.jsonl"
    run(tasks or s["tasks"], members, s["llm"], s["store"], s["histories"], out, "B", **kw, **QUIET)
    return _rows(out)


def test_round0_is_exactly_the_independent_run(setup):
    s, tmp = setup
    members = make_setup("B", ["fake"], 3)
    ind = {r["task_id"]: r for r in _go(setup, "ind", members)}
    for r in _go(setup, "deb", members, protocol="debate", rounds=2):
        assert len(r["rounds"]) == 3 and all(len(x["members"]) == 3 for x in r["rounds"])
        assert r["rounds"][0]["p"] == ind[r["task_id"]]["p"]  # paired comparison is valid
        assert r["p"] == r["rounds"][-1]["p"]
        assert "raw" not in r["rounds"][0]["members"][0]


def test_each_member_sees_only_the_others_anonymised(setup):
    s, tmp = setup
    row = _go(setup, "deb", make_setup("B", ["fake"], 3), s["tasks"][:1], protocol="debate", rounds=1)[0]
    r0 = [m["probability"] for m in row["rounds"][0]["members"]]
    calls = [json.loads(l) for l in (tmp / "calls.jsonl").read_text().splitlines()]
    round1 = [c for c in calls if c["messages"][-1]["content"].startswith("Round 1")]
    assert len(round1) == 3
    for c in round1:
        prompt = c["messages"][-1]["content"]
        assert "Analyst A" in prompt and "Analyst B" in prompt and "Analyst C" not in prompt
        assert "fake" not in prompt.split("Reasoning")[0]  # no model names before reasoning
        shown = sorted(re.findall(r"probability_up = ([0-9]+\.[0-9]+)", prompt))
        others = sorted(f"{p:.2f}" for i, p in enumerate(r0) if i != c["sample_idx"])
        assert shown == others
        assert c["messages"][-2]["role"] == "assistant"  # sees its own previous answer


def test_reflect_is_a_placebo_with_nothing_from_the_others(setup):
    s, tmp = setup
    members = make_setup("B", ["fake"], 3)
    debate = _go(setup, "deb", members, protocol="debate", rounds=1)
    n_calls = len((tmp / "calls.jsonl").read_text().splitlines())
    reflect = _go(setup, "ref", members, protocol="reflect", rounds=1)
    new = [json.loads(l) for l in (tmp / "calls.jsonl").read_text().splitlines()[n_calls:]]
    second_look = [c for c in new if len(c["messages"]) > 2]
    assert len(second_look) == 9 and not any("Analyst" in c["messages"][-1]["content"] for c in second_look)
    assert [r["rounds"][0]["p"] for r in reflect] == [r["rounds"][0]["p"] for r in debate]


def test_debate_needs_two_members_and_a_round(setup):
    with pytest.raises(ValueError, match="two members"):
        _go(setup, "x", [("fake", 0)], protocol="debate", rounds=2)
    with pytest.raises(ValueError, match="round"):
        _go(setup, "x", make_setup("B", ["fake"]), protocol="debate", rounds=0)


def _m(ps):
    return {"p": sum(ps) / len(ps), "dispersion": 0.1,
            "members": [{"model_key": k, "probability": p, "parse_ok": True}
                        for k, p in zip(["claude", "gpt", "deepseek"], ps)]}


def _debate_row(tid, y, r0, rf):
    return {"task_id": tid, "label": y, "reported_on": "2024-01-01", "rounds": [_m(r0), _m(rf)]}


def test_flips_and_herding():
    rows = [
        # wrong -> right. Most confident (0.2) != most accurate (0.7); group moved to 0.7.
        _debate_row("t1", 1, [0.2, 0.3, 0.7], [0.6, 0.6, 0.7]),
        # right -> wrong. Most confident (0.3) is also most accurate: no conflict.
        _debate_row("t2", 0, [0.3, 0.4, 0.6], [0.6, 0.6, 0.6]),
    ]
    d = score_debate(rows)
    assert d["flips"] == {"wrong_to_right": 1, "right_to_wrong": 1}
    h = d["herding"]
    assert h["tasks_where_confident_member_was_not_most_accurate"] == 1
    assert h["group_moved_toward_most_accurate"] == 1 and h["group_moved_toward_most_confident"] == 0
    assert d["by_model"]["claude"]["mean_abs_revision"] == pytest.approx(0.35)
    assert len(d["per_round"]) == 2


def test_two_by_two_interaction_sign():
    # same-model debate changes nothing; diverse debate moves toward the truth
    same = [_debate_row(f"t{i}", 1, [0.6] * 3, [0.6] * 3) for i in range(5)]
    div = [_debate_row(f"t{i}", 1, [0.6] * 3, [0.8] * 3) for i in range(5)]
    r = two_by_two(same, div)
    assert r["n_tasks"] == 5
    assert r["effect_of_working_together_same_model"]["mean"] == 0
    assert r["interaction_diversity_x_together"]["mean"] < 0  # together helps more when diverse


def test_placebo_separates_second_look_from_hearing_colleagues():
    # Everyone improves from 0.6 to 0.7 just by looking again; only the diverse debate adds more.
    def rows(final):
        return [_debate_row(f"t{i}", 1, [0.6] * 3, [final] * 3) for i in range(5)]
    r = two_by_two(rows(0.7), rows(0.8), rows(0.7), rows(0.7))
    assert r["effect_of_working_together_same_model"]["mean"] < 0      # looks like teamwork...
    assert r["effect_of_hearing_colleagues_same_model"]["mean"] == 0   # ...but it's the second look
    assert r["effect_of_hearing_colleagues_diverse_models"]["mean"] < 0
    assert "warning" not in r and "warning" in two_by_two(rows(0.7), rows(0.8))


def test_score_includes_rounds_and_uses_round0_for_leakage(setup):
    s, _ = setup
    rep = score(_go(setup, "deb", make_setup("B", ["fake"], 3), protocol="debate", rounds=1),
                s["tasks"], load_models())
    assert rep["rounds"]["n"] == 3 and "fake" in rep["leakage_test"]
