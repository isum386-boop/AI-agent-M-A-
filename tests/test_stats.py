import random
import statistics

import pytest

from era.stats import mean_ci, t_critical


def test_t_critical_matches_tables():
    for df, t in {1: 12.706, 4: 2.776, 7: 2.365, 12: 2.179, 30: 2.042, 200: 1.972}.items():
        assert t_critical(df) == pytest.approx(t, abs=0.003)


def test_without_clusters_it_is_the_ordinary_interval():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    se = statistics.stdev(xs) / 5 ** 0.5
    assert mean_ci(xs)["ci95"] == pytest.approx([3 - 2.776 * se, 3 + 2.776 * se], abs=1e-3)


def _shocked(rng, firms=25, quarters=12):
    """True mean 0, but every firm in a quarter shares that quarter's shock."""
    q = [rng.gauss(0, 1) for _ in range(quarters)]
    rows = [(q[j] + rng.gauss(0, 1), i, j) for i in range(firms) for j in range(quarters)]
    return [r[0] for r in rows], {"firms": [r[1] for r in rows], "quarters": [r[2] for r in rows]}


def test_clustered_intervals_cover_the_truth_and_naive_ones_do_not():
    rng = random.Random(7)
    naive = clustered = 0
    for _ in range(300):
        xs, groups = _shocked(rng)
        lo, hi = mean_ci(xs)["ci95"]
        naive += lo <= 0 <= hi
        lo, hi = mean_ci(xs, groups)["ci95"]
        clustered += lo <= 0 <= hi
    assert naive / 300 < 0.55       # "95%" intervals that are right about half the time or less
    assert clustered / 300 > 0.90


def test_warns_when_there_are_too_few_quarters():
    xs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    firms = list("abcdef")
    assert "one quarter" in mean_ci(xs, {"firms": firms, "quarters": ["q"] * 6})["warning"]
    assert "only 2 quarters" in mean_ci(xs, {"firms": firms, "quarters": list("qqqrrr")})["warning"]
