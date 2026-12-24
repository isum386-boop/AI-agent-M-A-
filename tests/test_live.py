import json
from datetime import date

import pytest

from era.live import lock, resolve
from era.tasks import EpsObs, Task, save_tasks

END = date(2026, 12, 31)


@pytest.fixture
def live_run(tmp_path):
    tasks = [Task(f"{f}-{END}", f, date(2026, 12, 24), END, None, None, None, None, 1.0) for f in "AB"]
    save_tasks(tasks, tmp_path / "upcoming.jsonl")
    d = tmp_path / "results" / "q4"
    d.mkdir(parents=True)
    (d / "run.json").write_text("{}")
    (d / "predictions.jsonl").write_text("".join(json.dumps(
        {"task_id": t.task_id, "ticker": t.ticker, "p": 0.7, "label": None,
         "made_at": "2026-12-24T12:00:00+00:00"}) + "\n" for t in tasks))
    return tmp_path


def test_lock_then_resolve(live_run):
    locked = live_run / "forecasts" / "q4"
    assert lock(live_run / "results" / "q4", live_run / "upcoming.jsonl", locked)["forecasts"] == 2
    with pytest.raises(ValueError, match="never replaced"):
        lock(live_run / "results" / "q4", live_run / "upcoming.jsonl", locked)
    hist = {f: [EpsObs(f, date(2026, 10, 1), END, 1.5, date(2027, 2, 10), "x", comparative=1.0)] for f in "AB"}
    released = {f"A-{END}": date(2027, 1, 20), f"B-{END}": date(2026, 12, 23)}  # B was already out
    info = resolve(locked, hist, released, live_run / "out")
    assert info == {"forecasts": 1, "resolved": 1, "void": [f"B-{END}"]}
    row = json.loads((live_run / "out" / "predictions.jsonl").read_text())
    assert row["label"] == 1 and row["reported_on"] == "2027-02-10"


def test_edited_forecasts_are_rejected(live_run):
    locked = live_run / "forecasts" / "q4"
    lock(live_run / "results" / "q4", live_run / "upcoming.jsonl", locked)
    p = locked / "predictions.jsonl"
    p.write_text(p.read_text().replace("0.7", "0.9"))
    with pytest.raises(ValueError, match="changed after it was locked"):
        resolve(locked, {}, {}, live_run / "out")


def test_known_outcomes_cannot_be_locked(live_run):
    p = live_run / "results" / "q4" / "predictions.jsonl"
    p.write_text(p.read_text().replace('"label": null', '"label": 1'))
    with pytest.raises(ValueError, match="already known"):
        lock(live_run / "results" / "q4", live_run / "upcoming.jsonl", live_run / "forecasts" / "q4")
