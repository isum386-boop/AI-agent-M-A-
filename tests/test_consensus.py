"""All figures here are invented. Real I/B/E/S data must never appear in the repository."""
import csv
import gzip
import json
import random
from datetime import date, timedelta

import pytest

from era.consensus import ConsensusFeatures, build_tasks, codes, load
from era.features import CONSENSUS_FEATURES, FeatureBuilder
from era.regression import BEAT_ANALYSTS, report

COLUMNS = ["TICKER", "OFTIC", "STATPERS", "MEASURE", "FPI", "NUMEST", "NUMUP", "NUMDOWN", "MEDEST",
           "STDEV", "CURCODE", "FPEDATS", "ACTUAL", "ANNDATS_ACT"]
UNIVERSE = ["META"] + [f"F{i}" for i in range(24)]
QUARTER_ENDS = [date(y, m, d) for y in range(2010, 2026) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]


def _rows(seed=0):
    """25 invented firms. Upward revisions make a beat likelier; nothing else matters."""
    rng = random.Random(seed)
    for i, firm in enumerate(UNIVERSE):
        for end in QUARTER_ENDS:
            start, drift = rng.uniform(1, 2), rng.gauss(0, 0.05)
            final = start * (1 + drift)
            beat = rng.random() < 0.65 + 5 * max(-0.07, min(0.06, drift))
            actual = final * (1.03 if beat else 0.97)
            announced = end + timedelta(days=rng.randint(15, 40))
            for k in range(5):  # monthly summaries, the last one after the quarter has ended
                taken = end - timedelta(days=110 - 30 * k)
                median = start + (final - start) * min(k / 3, 1) + (9 if k == 4 else 0)
                stock = "FB" if firm == "META" and taken < date(2022, 6, 9) else firm
                yield [f"I{i}", stock, taken, "EPS", 7 if k < 1 else 6, 20, 0, 0, round(median, 4), 0.05,
                       "USD", end, round(actual, 4), announced]
    yield ["OLD", "META", date(2009, 1, 15), "EPS", 6, 5, 0, 0, 0.1, 0.01, "USD", date(2009, 3, 31), 0.2,
           date(2009, 4, 20)]  # another company that once used the ticker META


def _write(path, rows, columns=COLUMNS, fmt="%Y-%m-%d"):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows([v.strftime(fmt) if isinstance(v, date) else v for v in r] for r in rows)
    return path


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    path = _write(tmp_path_factory.mktemp("d") / "ibes.csv", _rows())
    quarters, info = load(path, UNIVERSE)
    tasks, dropped = build_tasks(quarters, date(2010, 1, 1))
    return quarters, info, tasks, dropped


def test_firm_keeps_its_history_through_a_ticker_change(loaded):
    quarters, info, _, _ = loaded
    meta = [q for q in quarters if q.ticker == "META"]
    assert len(meta) == len(QUARTER_ENDS)                       # FB years included
    assert date(2009, 3, 31) not in {q.end for q in meta}       # the unrelated old META is not
    assert info["firms_found"] == 25 and info["firms_missing"] == []


@pytest.mark.parametrize("name, fmt", [("a.csv", "%Y%m%d"), ("b.csv.gz", "%d%b%Y"), ("c.csv", "%m/%d/%Y"),
                                       ("d.csv", "%d/%m/%Y")])
def test_reads_every_wrds_date_format_and_gzip(tmp_path, loaded, name, fmt):
    assert load(_write(tmp_path / name, _rows(), fmt=fmt), UNIVERSE)[0] == loaded[0]


def test_uses_the_estimate_that_stood_when_the_quarter_ended(loaded):
    quarters, _, tasks, _ = loaded
    q = {(q.ticker, q.end): q for q in quarters}
    for t in tasks[:50]:
        s = [s for s in q[t.ticker, t.period_end].summaries if s.taken < t.period_end]
        assert t.prior_year_eps == s[-1].median < 5             # never the later one (+9)


def test_a_rounding_difference_is_not_a_beat(tmp_path):
    base = ["I", "F0", date(2020, 3, 19), "EPS", 6, 9, 0, 0, 1.2345, .1, "USD", date(2020, 3, 31)]
    for actual, beat in ((1.2346, 0), (1.2345, 0), (1.2445, 1), (1.20, 0)):
        path = _write(tmp_path / "r.csv", [base + [actual, date(2020, 4, 20)]])
        assert build_tasks(load(path, UNIVERSE)[0], date(2010, 1, 1))[0][0].label == beat


def test_clear_errors(tmp_path):
    rows = list(_rows())[:20]
    drop = COLUMNS.index("ACTUAL")
    short = _write(tmp_path / "s.csv", [r[:drop] + r[drop + 1:] for r in rows], COLUMNS[:drop] + COLUMNS[drop + 1:])
    with pytest.raises(ValueError, match="missing: ACTUAL"):
        load(short, UNIVERSE)
    annual = _write(tmp_path / "y.csv", [r[:4] + [1] + r[5:] for r in rows])
    with pytest.raises(ValueError, match="FPI"):
        load(annual, UNIVERSE)


def test_features_are_identical_when_the_future_is_deleted(tmp_path, loaded):
    quarters, _, tasks, _ = loaded
    day = date(2018, 6, 30)
    # Erase later summaries and results. The quarter being forecast keeps an invented result,
    # so that it still becomes a task; its value must not affect the features.
    rows = [r for r in _rows() if r[2] < day and r[11] <= day]
    rows = [r if r[13] < day else r[:12] + ([-99.0, day + timedelta(days=9)]) for r in rows]
    cut, _ = load(_write(tmp_path / "cut.csv", rows), UNIVERSE)
    cut_tasks, _ = build_tasks(cut, date(2010, 1, 1))
    full = ConsensusFeatures(quarters, tasks, FeatureBuilder({}, {}))
    past = ConsensusFeatures(cut, cut_tasks, FeatureBuilder({}, {}))
    checked = 0
    for t in tasks:
        if t.period_end == day:
            twin = next(c for c in cut_tasks if c.task_id == t.task_id)
            assert full.build(t) == past.build(twin)
            checked += 1
    assert checked == 25


def test_finds_the_planted_effect_and_publishes_only_averages(loaded):
    quarters, _, tasks, _ = loaded
    build = ConsensusFeatures(quarters, tasks, FeatureBuilder({}, {})).build
    result, _ = report(tasks, {t.task_id: build(t) for t in tasks}, BEAT_ANALYSTS, date(2026, 12, 31))
    e = {x["feature"]: x for x in result["effects"]}
    assert list(e) == list(CONSENSUS_FEATURES)
    assert e["revision"]["ci95"][0] > 8                         # planted
    assert e["beat_record"]["ci95"][0] < 0 < e["beat_record"]["ci95"][1]
    assert result["scores"]["regression"]["brier"] < result["scores"]["firm_base_rate"]["brier"]
    text = json.dumps(result)
    assert not any(f'"{f}"' in text for f in UNIVERSE) and "medest" not in text.lower()


def test_licensed_tasks_are_never_sent_to_a_model(loaded, tmp_path):
    from era.experiment import run
    with pytest.raises(ValueError, match="generative AI"):
        run(loaded[2][:1], [("fake", 0)], None, None, {}, tmp_path / "p.jsonl", "A")


def test_codes_include_former_tickers():
    assert codes(["META", "AAPL"]) == ["AAPL", "FB", "META"]


def test_git_ignores_licensed_files():
    import subprocess
    from era.config import ROOT
    for name in ("data/ibes.csv", "ibes.csv", "docs/my_ibes_download.csv.gz", "data/consensus_tasks.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", name], cwd=ROOT).returncode == 0, name


def test_published_code_list_is_current():
    from era.config import ROOT
    universe = [l.strip() for l in (ROOT / "universe.txt").read_text().splitlines() if l.strip() and l[0] != "#"]
    assert (ROOT / "wrds_codes.txt").read_text().split() == codes(universe)


def test_late_results_are_not_used_before_they_come_out(tmp_path):
    def quarter(end, announced):
        return ["I", "F0", end - timedelta(days=12), "EPS", 6, 9, 0, 0, 1.0, .1, "USD", end, 1.5, announced]
    path = _write(tmp_path / "late.csv", [quarter(date(2020, 3, 31), date(2020, 7, 15)),  # after Q2 ended
                                          quarter(date(2020, 6, 30), date(2020, 8, 1))])
    quarters, _ = load(path, UNIVERSE)
    tasks, _ = build_tasks(quarters, date(2010, 1, 1))
    f = ConsensusFeatures(quarters, tasks, FeatureBuilder({}, {})).build(tasks[1])
    assert f["beat_record"] is None and f["last_surprise"] is None


def test_reads_the_columns_the_wrds_form_really_offers(tmp_path, loaded):
    """The form can't output FPI or MEASURE; FISCALP says whether a row is quarterly."""
    keep = [i for i, c in enumerate(COLUMNS) if c not in ("FPI", "MEASURE")]
    cols = [COLUMNS[i] for i in keep] + ["FISCALP"]
    rows = [[r[i] for i in keep] + ["QTR"] for r in _rows()]
    path = _write(tmp_path / "form.csv", rows + [[*r[:-1], "ANN"] for r in rows[:30]], cols)
    quarters, info = load(path, UNIVERSE)
    assert quarters == loaded[0] and info["columns_missing"] == []
    with pytest.raises(ValueError, match="No quarterly"):
        load(_write(tmp_path / "ann.csv", [[*r[:-1], "ANN"] for r in rows[:30]], cols), UNIVERSE)


def test_reads_a_file_resaved_by_excel(tmp_path, loaded):
    path = _write(tmp_path / "excel.csv", _rows(), fmt="%d/%m/%Y")
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())  # Excel's invisible UTF-8 marker
    assert load(path, UNIVERSE)[0] == loaded[0]
