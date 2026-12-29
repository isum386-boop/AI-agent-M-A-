import copy
import math
import random
from datetime import date, timedelta

import numpy as np
import pytest
from conftest import entry, facts_from

from era.charts import by_year_chart, effects_chart
from era.features import FEATURES, FeatureBuilder, scaled_change, yoy_series
from era.regression import BEAT_LAST_YEAR, Logit, calibration, effects, walk_forward
from era.tasks import Task, build_tasks, quarterly_eps

NAMES = list(FEATURES)


def test_scaled_change_copes_with_losses_and_zero():
    assert scaled_change(1.5, 1.0) == pytest.approx(1 / 3)
    assert scaled_change(0.5, -0.5) == 2.0   # loss to profit is a rise
    assert scaled_change(-1.0, -0.5) == -0.5  # a deeper loss is a fall
    assert scaled_change(0, 0) == 0


def _firm(seed: int):
    """Six years of quarterly EPS, sales and profit, each filing reprinting last year's."""
    rng = random.Random(seed)
    ends = [date(y, m, d) for y in range(2015, 2021) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]
    val = {e: {"eps": round(rng.uniform(0.5, 3), 2), "sales": rng.uniform(80, 120), "ni": rng.uniform(5, 15)}
           for e in ends}
    out = {"eps": [], "sales": [], "ni": []}
    for i, e in enumerate(ends):
        filed = e + timedelta(days=35)
        for k, rows in out.items():
            for end in [e] + ([ends[i - 4]] if i >= 4 else []):
                rows.append(entry(str(end - timedelta(days=89)), str(end), val[end][k], str(filed)))
    f = facts_from(out["eps"])
    f["facts"]["us-gaap"]["Revenues"] = {"units": {"USD": out["sales"]}}
    f["facts"]["us-gaap"]["NetIncomeLoss"] = {"units": {"USD": out["ni"]}}
    return f


def _truncate(facts: dict, before: date) -> dict:
    out = copy.deepcopy(facts)
    for body in out["facts"]["us-gaap"].values():
        for unit, rows in body["units"].items():
            body["units"][unit] = [r for r in rows if r["filed"] < before.isoformat()]
    return out


def test_features_are_identical_when_the_future_is_deleted():
    """The strongest leakage check: erase everything filed from as_of on; nothing may change."""
    facts = {f"F{i}": _firm(i) for i in range(12)}
    end = date(2019, 6, 30)
    t = Task(f"F3-{end}", "F3", end, end, None, None, None, None)

    def build(fs):
        return FeatureBuilder(fs, {k: quarterly_eps(f, k) for k, f in fs.items()}).build(t)
    full = build(facts)
    assert full == build({k: _truncate(f, end) for k, f in facts.items()})
    assert set(full) == set(NAMES) and None not in full.values()


def test_head_start_compares_latest_eps_with_the_figure_to_beat():
    f = _firm(3)
    hist = quarterly_eps(f, "F3")
    t = next(t for t in build_tasks(hist, date(2019, 1, 1), date(2019, 12, 31)) if t.period_end.month == 6)
    b = FeatureBuilder({"F3": f}, {"F3": hist})
    latest = next(o.eps for o in hist if o.period_end == date(2019, 3, 31))
    assert b.build_tough(t)["head_start"] == pytest.approx(scaled_change(latest, t.known_prior_eps))
    cut = _truncate(f, t.as_of)
    assert FeatureBuilder({"F3": cut}, {"F3": quarterly_eps(cut, "F3")}).build_tough(t) == b.build_tough(t)


def test_growth_survives_a_change_of_accounting_tag_and_derives_q4():
    f = {"facts": {"us-gaap": {
        "SalesRevenueNet": {"units": {"USD": [entry("2017-01-01", "2017-03-31", 100, "2017-05-01"),
                                              entry("2016-01-01", "2016-03-31", 80, "2017-05-01")]}},
        "Revenues": {"units": {"USD": [
            entry("2018-01-01", "2018-09-30", 330, "2018-11-01"), entry("2017-01-01", "2017-09-30", 300, "2018-11-01"),
            entry("2018-01-01", "2018-12-31", 450, "2019-02-01", "10-K"),
            entry("2017-01-01", "2017-12-31", 410, "2019-02-01", "10-K")]}}}}}
    s = yoy_series(f, ("Revenues", "SalesRevenueNet"))
    assert (s[date(2017, 3, 31)].now, s[date(2017, 3, 31)].year_ago) == (100, 80)
    assert (s[date(2018, 12, 31)].now, s[date(2018, 12, 31)].year_ago) == (120, 110)


def test_logit_recovers_known_weights_and_handles_gaps():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 2))
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(0.5 + 1.0 * x[:, 0] - 0.7 * x[:, 1])))).astype(float)
    assert Logit(0.0).fit(x, y).beta == pytest.approx([0.5, 1.0, -0.7], abs=0.06)
    m = Logit(0.0).fit(x, y)
    assert m.predict(np.array([[np.nan, np.nan]]))[0] == pytest.approx(m.predict(m.mean[None, :])[0])


def _panel(n_quarters=16, firms=40):
    rng = random.Random(1)
    tasks, feats = [], {}
    for q in range(n_quarters):
        end = date(2014 + q // 4, (3, 6, 9, 12)[q % 4], (31, 30, 30, 31)[q % 4])
        for i in range(firms):
            f = {n: rng.gauss(0, 1) for n in NAMES}
            up = int(rng.random() < 1 / (1 + math.exp(-1.5 * f["eps_momentum"])))
            t = Task(f"F{i}-{end}", f"F{i}", end, end, 1.0, 1.0, up, end + timedelta(days=30))
            tasks.append(t)
            feats[t.task_id] = f
    return tasks, feats


def test_walk_forward_ignores_outcomes_not_yet_published():
    tasks, feats = _panel()
    target = date(2016, 12, 31)
    before = walk_forward(tasks, feats, 3.0, date(2016, 9, 30), target)
    flipped = [t if t.reported_on < target else Task(**{**t.__dict__, "label": 1 - t.label}) for t in tasks]
    assert before and before == walk_forward(flipped, feats, 3.0, date(2016, 9, 30), target)


def test_effects_find_the_feature_that_matters():
    tasks, feats = _panel()
    e = {x["feature"]: x for x in effects(tasks, feats, 3.0, BEAT_LAST_YEAR)}
    assert e["eps_momentum"]["ci95"][0] > 15
    assert sum(x["ci95"][0] <= 0 <= x["ci95"][1] for n, x in e.items() if n != "eps_momentum") >= 5


def test_calibration_groups():
    c = calibration([0.1] * 5 + [0.9] * 5, [0, 0, 0, 0, 1, 1, 1, 1, 1, 0], bins=2)
    assert [(g["n"], g["happened"]) for g in c] == [(5, 0.2), (5, 0.8)]


def test_charts_are_valid_and_do_not_overclaim():
    import xml.dom.minidom
    years = [{"year": 2020 + i, "regression": r, "rival": p}
             for i, (r, p) in enumerate([(0.20, 0.22), (0.21, 0.2101), (0.24, 0.23)])]
    svg = by_year_chart(years)
    xml.dom.minidom.parseString(svg)
    assert "beat the simple rule in 1 of 3 years and tied in 1" in svg
    tasks, feats = _panel()
    xml.dom.minidom.parseString(effects_chart(effects(tasks, feats, 3.0, BEAT_LAST_YEAR)))
