"""What the regression knows about a firm on the day of the forecast.

Seven numbers, chosen from economic reasoning before looking at any result. Each has an
expected sign, so a surprising coefficient is informative rather than something to explain
away. Everything uses only filings made before as_of.
"""
from __future__ import annotations

import math
import statistics
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from .tasks import (NINE_MONTHS, QUARTER, YEAR, EpsObs, Task, _entries, _label, _with_comparatives,
                    _year_before, eps_known_as_of)

# name -> (what it measures, expected sign, why)
FEATURES: dict[str, tuple[str, int, str]] = {
    "eps_momentum": ("latest quarter's EPS change on a year earlier", 1,
                     "good and bad runs persist: contracts, demand and costs move slowly"),
    "eps_trend": ("average EPS change over the three quarters before that", 1,
                  "a longer run is stronger evidence than one quarter"),
    "sales_growth": ("latest quarter's sales growth on a year earlier", 1,
                     "profit growth needs either more sales or fatter margins"),
    "margin_change": ("change in net profit margin on a year earlier", 1,
                      "a margin gain takes about a year to drop out of the comparison"),
    "tough_comparison": ("how much EPS jumped in the quarter now being compared against", -1,
                         "an unusually good quarter last year is harder to beat"),
    "breadth": ("share of all firms whose latest results showed EPS up", 1,
                "firms share the same economy"),
    "market_sales_growth": ("median sales growth across all firms' latest results", 1,
                            "economy-wide demand"),
}
# Added after the AI beat the regression at "beat last year", as a fairness check. The AI's
# prompt shows recent EPS next to the figure to beat; the seven features above never compare
# the two directly. Chosen on data up to 2017 (Brier 0.2086 against 0.2163).
TOUGH_FEATURES: dict[str, tuple[str, int, str]] = {**FEATURES, "head_start": (
    "latest quarter's EPS compared with the EPS to beat", 1,
    "a firm already earning more than the target only has to stand still")}
CONSENSUS_FEATURES: dict[str, tuple[str, int, str]] = {
    "beat_record": ("share of the firm's last four quarters that beat analysts", 1,
                    "some firms habitually guide analysts low"),
    "last_surprise": ("size of the latest surprise", 1,
                      "analysts adjust too slowly to news"),
    "revision": ("change in the median estimate over the past three months", 1,
                 "revisions tend to continue in the same direction"),
    "upgrade_balance": ("analysts raising minus lowering estimates this month, as a share", 1,
                        "the same, but counting analysts instead of cents"),
    "disagreement": ("spread of estimates relative to their size", -1,
                     "firms hard to forecast lose their easy beats"),
    "beat_breadth": ("share of all firms whose latest results beat analysts", 1,
                     "firms share the same economy"),
    "eps_momentum": ("latest quarter's EPS change on a year earlier", 0,
                     "public, so analysts should already have used it"),
    "sales_growth": ("latest quarter's sales growth on a year earlier", 0,
                     "public, so analysts should already have used it"),
}
SALES = ("RevenueFromContractWithCustomerExcludingAssessedTax",
         "RevenueFromContractWithCustomerIncludingAssessedTax", "Revenues",
         "RevenuesNetOfInterestExpense", "SalesRevenueNet", "SalesRevenueGoodsNet")
PROFIT = ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss")
RECENT_DAYS = 100  # "latest results" across firms: about one earnings season


@dataclass(frozen=True)
class YoY:
    period_end: date
    filed: date
    now: float
    year_ago: float  # as reprinted in the same filing, so the two are like for like


def yoy_series(facts: dict, concepts: tuple[str, ...]) -> dict[date, YoY]:
    """Quarterly figure and its year-ago comparative, using the first concept that has both.
    (Firms switch tags over time; reading both numbers from one filing avoids mixing them.)"""
    out: dict[date, YoY] = {}
    for concept in concepts:
        for end, e in _with_comparatives(_entries(facts, concept, "USD", QUARTER)).items():
            if e["comparative"] is not None:
                out.setdefault(end, YoY(end, e["filed"], e["val"], e["comparative"]))
        nines = {e["start"]: e for e in
                 _with_comparatives(_entries(facts, concept, "USD", NINE_MONTHS)).values()}
        for end, fy in _with_comparatives(_entries(facts, concept, "USD", YEAR)).items():
            nine = nines.get(fy["start"])
            if (nine and nine["filed"] <= fy["filed"] and fy["comparative"] is not None
                    and nine["comparative"] is not None):
                out.setdefault(end, YoY(end, fy["filed"], fy["val"] - nine["val"],
                                        fy["comparative"] - nine["comparative"]))
    return out


def scaled_change(now: float, before: float) -> float:
    """Change as a share of the larger figure: -2 to 2, and sensible when EPS is near zero or
    negative, where a percentage change is meaningless."""
    size = max(abs(now), abs(before))
    return (now - before) / size if size else 0.0


def _clip(x: float, limit: float) -> float:
    return max(-limit, min(limit, x))


def _growth(s: YoY | None) -> float | None:
    if s is None or s.now <= 0 or s.year_ago <= 0:
        return None
    return _clip(math.log(s.now / s.year_ago), 0.5)


class FeatureBuilder:
    def __init__(self, facts: dict[str, dict], histories: dict[str, list[EpsObs]]):
        self.histories = histories
        self.eps: dict[str, dict[date, tuple[date, float]]] = {}
        self.sales = {t: yoy_series(f, SALES) for t, f in facts.items()}
        self.profit = {t: yoy_series(f, PROFIT) for t, f in facts.items()}
        ups, growth = [], []
        for ticker, hist in histories.items():
            changes = {}
            for o in hist:
                labelled = _label(o, hist)
                if labelled:
                    changes[o.period_end] = (o.filed, scaled_change(o.eps, labelled[0]))
                    ups.append((o.filed, ticker, float(labelled[1])))
            self.eps[ticker] = changes
            for s in self.sales.get(ticker, {}).values():
                g = _growth(s)
                if g is not None:
                    growth.append((s.filed, ticker, g))
        self._ups, self._growth = sorted(ups), sorted(growth)

    def _across_firms(self, table: list[tuple[date, str, float]], as_of: date, average) -> float | None:
        """Each firm's latest value filed in the RECENT_DAYS before as_of, averaged."""
        lo = bisect_left(table, (as_of - timedelta(days=RECENT_DAYS), "", -math.inf))
        hi = bisect_left(table, (as_of, "", -math.inf))
        latest = {ticker: value for _, ticker, value in table[lo:hi]}
        return average(latest.values()) if len(latest) >= 10 else None

    def build_tough(self, t: Task) -> dict[str, float | None]:
        known = eps_known_as_of(self.histories[t.ticker], t.as_of)
        head_start = (scaled_change(known[-1].eps, t.known_prior_eps)
                      if known and t.known_prior_eps is not None else None)
        return {**self.build(t), "head_start": head_start}

    def build(self, t: Task) -> dict[str, float | None]:
        known = sorted((end, change) for end, (filed, change) in self.eps[t.ticker].items()
                       if filed < t.as_of and end < t.period_end)
        recent = [(end, c) for end, c in known if (t.period_end - end).days <= 400]
        changes = [c for _, c in recent]
        last = recent[-1][0] if recent else None
        year_ago = _year_before(t.period_end, [end for end, _ in known])

        def latest(series: dict[date, YoY]) -> YoY | None:
            s = series.get(last) if last else None
            return s if s and s.filed < t.as_of else None
        sales, profit = latest(self.sales[t.ticker]), latest(self.profit[t.ticker])
        margin = None
        if sales and profit and sales.now > 0 and sales.year_ago > 0:
            margin = _clip(profit.now / sales.now - profit.year_ago / sales.year_ago, 0.3)
        return {
            "eps_momentum": changes[-1] if changes else None,
            "eps_trend": statistics.fmean(changes[-4:-1]) if len(changes) >= 2 else None,
            "sales_growth": _growth(sales),
            "margin_change": margin,
            "tough_comparison": dict(known)[year_ago] if year_ago else None,
            "breadth": self._across_firms(self._ups, t.as_of, statistics.fmean),
            "market_sales_growth": self._across_firms(self._growth, t.as_of, statistics.median),
        }
