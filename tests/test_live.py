import json
from datetime import date

import pytest

from era.live import lock, resolve, score
from era.tasks import EpsObs, Task

END = date(2026, 12, 31)


def _lock(tmp_path, name="q4", **change):
    tasks = [Task(f"{f}-{END}", f, date(2026, 12, 31), END, None, None, None, None, 1.0) for f in "AB"]
    rows = [{"task_id": t.task_id, "ticker": t.ticker, "period_end": str(END), "p": 0.7, "label": None,
             "made_at": "2026-12-31T12:00:00+00:00"} | change for t in tasks]
    ids = [t.task_id for t in tasks]
    return lock(rows, {"m": 1}, tasks, dict.fromkeys(ids, 0.5), dict.fromkeys(ids, 0.6), tmp_path / name)


def test_lock_writes_all_three_forecasts_once(tmp_path):
    assert _lock(tmp_path)["forecasts"] == 2
    line = (tmp_path / "q4" / "forecasts.csv").read_text().splitlines()[1]
    assert line.endswith("0.5,0.7,0.6,0.6")  # regression, AI, their plain average, past share
    with pytest.raises(ValueError, match="never replaced"):
        _lock(tmp_path)


def test_late_forecasts_are_void_and_results_filled_in(tmp_path):
    _lock(tmp_path)
    hist = {f: [EpsObs(f, date(2026, 10, 1), END, 1.5, date(2027, 2, 10), "x", comparative=1.0)] for f in "AB"}
    released = {f"A-{END}": date(2027, 1, 20), f"B-{END}": date(2026, 12, 30)}  # B was already out
    rows, void = resolve(tmp_path / "q4", hist, released)
    assert void == [f"B-{END}"] and [(r["ticker"], r["label"]) for r in rows] == [("A", 1)]


def test_edited_forecasts_are_rejected(tmp_path):
    _lock(tmp_path)
    p = tmp_path / "q4" / "forecasts.csv"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))  # Windows line endings are fine
    resolve(tmp_path / "q4", {}, {})
    p.write_text(p.read_text().replace("0.7", "0.9"))
    with pytest.raises(ValueError, match="changed after it was locked"):
        resolve(tmp_path / "q4", {}, {})


def test_known_outcomes_cannot_be_locked(tmp_path):
    with pytest.raises(ValueError, match="already known"):
        _lock(tmp_path, label=1)


def test_the_verdict_waits_for_four_finished_seasons():
    def season(n, blend=0.9):
        return [{"season": f"s{n}", "ticker": f"F{i}", "quarter": f"q{n}", "label": 1, "regression": 0.6 + 0.001 * i,
                 "ai": 0.9, "blend": blend + 0.001 * (n + i % 3), "past_share_of_rises": 0.6} for i in range(10)]
    three = [r for n in range(3) for r in season(n)]
    assert score(three)["verdict"].startswith("too early")
    four = three + season(3)
    assert score(four)["verdict"].startswith("yes")
    four[-1]["label"] = None  # one result still missing
    assert score(four)["verdict"].startswith("too early")
