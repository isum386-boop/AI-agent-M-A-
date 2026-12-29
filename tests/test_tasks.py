"""Labels: the part of the project where a silent mistake would poison every result."""
from collections import Counter
from datetime import date

from conftest import entry, facts_from

from era.tasks import (Task, build_tasks, eps_known_as_of, load_tasks, quarter_of, quarterly_eps,
                       resolve_task, save_tasks, spread_order, spread_sample, upcoming_task)

Y2023 = (date(2023, 1, 1), date(2023, 12, 31))


def test_labels_and_no_leakage(facts):
    tasks = build_tasks(quarterly_eps(facts, "FAKE"), *Y2023)
    assert [(t.period_end.month, t.label) for t in tasks] == [(3, 1), (6, 0), (9, 1)]
    assert all(t.reported_on > t.as_of for t in tasks)


def split_facts():
    """NVDA-style: EPS doubled, but a 10-for-1 split makes the raw figures look like a fall."""
    eps = [entry("2023-04-01", "2023-06-30", 2.50, "2023-08-01"),
           entry("2023-07-01", "2023-09-30", 3.00, "2023-11-01"),
           entry("2024-04-01", "2024-06-30", 0.50, "2024-08-01"),   # first filing after the split
           entry("2023-04-01", "2023-06-30", 0.25, "2024-08-01"),
           entry("2024-07-01", "2024-09-30", 0.60, "2024-11-01"),
           entry("2023-07-01", "2023-09-30", 0.30, "2024-11-01")]
    shares = [{**e, "val": 1e9 if e["val"] >= 2 else 1e10} for e in eps]
    return facts_from(eps, shares)


def test_stock_split_does_not_flip_the_label():
    hist = quarterly_eps(split_facts(), "SPLT")
    t = build_tasks(hist, date(2024, 6, 1), date(2024, 6, 30))[0]
    assert t.label == 1 and t.prior_year_eps == 0.25
    assert t.known_prior_eps == 2.50  # what an analyst saw on the day: the split wasn't filed yet


def test_eps_history_is_restated_once_the_split_is_on_file():
    hist = quarterly_eps(split_facts(), "SPLT")
    before = {o.period_end: o.eps for o in eps_known_as_of(hist, date(2024, 7, 1))}
    after = {o.period_end: o.eps for o in eps_known_as_of(hist, date(2024, 9, 30))}
    assert before[date(2023, 9, 30)] == 3.00 and after[date(2023, 9, 30)] == 0.30


def test_split_is_found_from_eps_when_share_counts_are_missing():
    f = split_facts()
    del f["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"]
    after = {o.period_end: o.eps for o in eps_known_as_of(quarterly_eps(f, "G"), date(2024, 9, 30))}
    assert after[date(2023, 9, 30)] == 0.30


def test_ordinary_restatement_is_not_mistaken_for_a_split():
    f = facts_from([entry("2023-04-01", "2023-06-30", 2.50, "2023-08-01"),
                    entry("2024-04-01", "2024-06-30", 2.60, "2024-08-01"),
                    entry("2023-04-01", "2023-06-30", 2.40, "2024-08-01")])
    assert {o.basis for o in quarterly_eps(f, "R")} == {1.0}


def test_q4_is_full_year_minus_nine_months():
    f = facts_from([
        entry("2022-01-01", "2022-09-30", 3.00, "2022-11-01"),
        entry("2022-01-01", "2022-12-31", 4.10, "2023-02-15", "10-K"),
        entry("2023-01-01", "2023-09-30", 3.60, "2023-11-01"),
        entry("2022-01-01", "2022-09-30", 3.00, "2023-11-01"),
        entry("2023-01-01", "2023-12-31", 4.60, "2024-02-15", "10-K"),
        entry("2022-01-01", "2022-12-31", 4.10, "2024-02-15", "10-K")])
    hist = quarterly_eps(f, "Q")
    assert [(o.period_end.year, o.eps, o.derived) for o in hist] == [(2022, 1.10, True), (2023, 1.00, True)]
    t = build_tasks(hist, *Y2023)[0]
    assert t.label == 0 and t.prior_year_eps == 1.10 and t.reported_on == date(2024, 2, 15)


def test_task_dropped_when_the_original_filing_is_missing():
    """A first filing a year late means XBRL lacks the original, so the date is wrong."""
    f = facts_from([entry("2022-01-01", "2022-03-31", 1.0, "2022-05-01"),
                    entry("2023-01-01", "2023-03-31", 1.3, "2024-05-01")])
    assert build_tasks(quarterly_eps(f, "L"), *Y2023) == []


def _tasks(n_quarters=6, per_quarter=30):
    ends = [date(2023, 3, 31), date(2023, 6, 30), date(2023, 9, 30), date(2023, 12, 31),
            date(2024, 3, 31), date(2024, 6, 30)][:n_quarters]
    return [Task(f"F{i}-{e}", f"F{i}", e, e, 1.0, 0.9, 1, date(2025, 1, 1)) for e in ends
            for i in range(per_quarter)]


def test_pilot_sample_covers_every_quarter_and_grows_consistently():
    small, big = spread_sample(_tasks(), 12), spread_sample(_tasks(), 40)
    assert set(Counter(quarter_of(t.period_end) for t in small).values()) == {2}
    assert big[:12] == small  # raising --limit keeps (and reuses) the earlier tasks
    assert spread_sample(_tasks(), 0) == _tasks()
    assert spread_order(_tasks())[:40] == big and len(spread_order(_tasks())) == len(_tasks())


def test_quarter_of_handles_odd_fiscal_year_ends():
    assert quarter_of(date(2026, 9, 30)) == quarter_of(date(2026, 10, 2)) == "2026Q3"
    assert quarter_of(date(2027, 1, 24)) == "2026Q4"


def test_upcoming_then_resolved(facts, tmp_path):
    e = facts["facts"]["us-gaap"]["EarningsPerShareDiluted"]["units"]["USD/shares"]
    e.append(entry("2022-10-01", "2022-12-31", 1.40, "2023-02-01"))
    hist = quarterly_eps(facts, "FAKE")
    t = upcoming_task(hist, date(2023, 12, 20))
    assert t.period_end == date(2023, 12, 31) and t.label is None and t.known_prior_eps == 1.40
    assert upcoming_task(hist, date(2024, 6, 1)) is None  # stale data: don't invent a quarter
    save_tasks([t], tmp_path / "t.jsonl")
    assert load_tasks(tmp_path / "t.jsonl") == [t]
    assert resolve_task(t, hist) == t                       # nothing filed yet
    e += [entry("2023-10-01", "2023-12-31", 1.20, "2024-02-01"),
          entry("2022-10-01", "2022-12-31", 1.40, "2024-02-01")]
    done = resolve_task(t, quarterly_eps(facts, "FAKE"))
    assert (done.label, done.target_eps, done.reported_on) == (0, 1.20, date(2024, 2, 1))
