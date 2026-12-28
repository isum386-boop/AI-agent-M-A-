"""Harder target: will a firm beat analysts? Uses I/B/E/S estimates from WRDS.

LICENCE. WRDS bans sharing this data and loading it into generative AI tools. So:
  - everything here runs on your own computer
  - the download and the tasks built from it stay in data/, which git ignores
  - what is printed and saved to docs/ is averages only, safe to publish or paste
  - `era run` refuses to send these tasks to an AI model

Target: is actual EPS above the median estimate that stood when the quarter ended? The
estimate is the last monthly I/B/E/S summary before that date, so everything the regression
sees was known then. I/B/E/S figures are the "street" EPS analysts forecast, which leaves out
one-off items; it can differ from the official GAAP figure used elsewhere in this project.
"""
from __future__ import annotations

import csv
import gzip
import io
import statistics
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from .features import RECENT_DAYS, FeatureBuilder, _clip, scaled_change
from .tasks import Task

# Earlier tickers of firms in universe.txt, so their full history is found.
OLD_TICKERS = {"FB": "META", "GOOG": "GOOGL", "PX": "LIN"}
REQUIRED = ("oftic", "ticker", "statpers", "fpedats", "medest", "actual", "anndats_act")
OPTIONAL = ("fiscalp", "numest", "numup", "numdown", "stdev", "curcode")
MAX_AGE_DAYS = 45   # the summary is monthly, so an older one means a month is missing
ROUNDING = 1.01e-4  # estimates and actuals are each rounded to four decimals
# Day-first and month-first can't be confused: quarters end on the 28th to 31st, so only one
# of the two can read every date in a file.
DATE_FORMATS = ("%Y-%m-%d", "%Y%m%d", "%Y/%m/%d", "%d%b%Y", "%d-%b-%Y", "%d/%m/%Y", "%m/%d/%Y")


@dataclass(frozen=True)
class Summary:
    """One month's analyst estimates for one quarter."""
    taken: date
    median: float
    spread: float | None
    analysts: float | None
    raised: float | None
    lowered: float | None


@dataclass
class Quarter:
    ticker: str
    end: date
    summaries: list[Summary]
    actual: float | None = None
    announced: date | None = None


def codes(universe: list[str]) -> list[str]:
    """Tickers to ask WRDS for, including former ones."""
    return sorted(set(universe) | {old for old, new in OLD_TICKERS.items() if new in universe})


def _open(path: Path) -> io.TextIOBase:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace", newline="")
    if path.suffix == ".zip":
        z = zipfile.ZipFile(path)
        inner = [n for n in z.namelist() if n.lower().endswith((".csv", ".txt"))]
        if len(inner) != 1:
            raise ValueError(f"{path.name} should contain exactly one CSV file.")
        return io.TextIOWrapper(z.open(inner[0]), encoding="utf-8-sig", errors="replace", newline="")
    return path.open(encoding="utf-8-sig", errors="replace", newline="")


def _number(s: str | None) -> float | None:
    s = (s or "").strip()
    return float(s) if s not in ("", ".", "NA", "NaN", "nan") else None


def _date_reader(sample: list[str]):
    """The one date format that reads every sampled value."""
    values = [v.strip() for v in sample if v and v.strip() not in (".", "")]
    for fmt in DATE_FORMATS:
        try:
            for v in values:
                datetime.strptime(v, fmt)
        except ValueError:
            continue
        return lambda s: datetime.strptime(s.strip(), fmt).date() if s and s.strip() not in (".", "") else None
    raise ValueError(f"Can't read dates like {values[0]!r}. In the WRDS form choose the date format YYYY-MM-DD.")


def load(path: Path, universe: list[str]) -> tuple[list[Quarter], dict]:
    """(quarters with their estimates, a summary of the file that is safe to share)."""
    with _open(path) as f:
        rows = [{(k or "").strip().lower(): v for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        raise ValueError(f"{path.name} has no rows.")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"{path.name} is missing: {', '.join(m.upper() for m in missing)}. "
                         "Run the WRDS query again with those variables ticked.")
    n_rows = len(rows)
    rows = [r for r in rows if (r.get("measure") or "EPS").strip().upper() == "EPS"
            and (r.get("curcode") or "USD").strip().upper() in ("USD", "")]
    # WRDS filters on the forecast period but doesn't always print it, so accept either column.
    if rows and "fpi" in rows[0]:
        rows = [r for r in rows if (r["fpi"] or "").strip() in ("6", "7", "8", "9")]
    if rows and "fiscalp" in rows[0]:
        rows = [r for r in rows if (r["fiscalp"] or "").strip().upper().startswith("Q")]
    if not rows:
        raise ValueError("No quarterly EPS estimates found. In the WRDS form tick Earnings Per Share (EPS), "
                         "and Quarter 1 (6) and Quarter 2 (7) as the forecast periods (FPI).")
    read = _date_reader([r[c] for r in rows for c in ("statpers", "fpedats", "anndats_act")])

    # A stock ticker can change (FB to META) or be reused by another firm. The I/B/E/S ticker
    # is permanent, so name each I/B/E/S firm by its latest stock ticker, and if two firms end
    # up with the same name, keep the one still being followed.
    latest: dict[str, tuple[date, str]] = {}
    for r in rows:
        when, stock = read(r["statpers"]), (r["oftic"] or "").strip().upper()
        if when and stock and when >= latest.get(r["ticker"], (date.min, ""))[0]:
            latest[r["ticker"]] = (when, stock)
    owner: dict[str, tuple[date, str]] = {}
    for ibes, (when, stock) in latest.items():
        name = OLD_TICKERS.get(stock, stock)
        if name in universe:
            owner[name] = max(owner.get(name, (date.min, "")), (when, ibes))
    name_of = {ibes: name for name, (_, ibes) in owner.items()}

    quarters: dict[tuple[str, date], Quarter] = {}
    unusable = 0
    for r in rows:
        name = name_of.get(r["ticker"])
        taken, end, median = read(r["statpers"]), read(r["fpedats"]), _number(r["medest"])
        if name is None:
            continue
        if taken is None or end is None or median is None:
            unusable += 1
            continue
        q = quarters.setdefault((name, end), Quarter(name, end, []))
        q.summaries.append(Summary(taken, median, *(_number(r.get(c)) for c in
                                                    ("stdev", "numest", "numup", "numdown"))))
        actual, announced = _number(r["actual"]), read(r["anndats_act"])
        if actual is not None and announced is not None:
            q.actual, q.announced = actual, announced
    out = sorted(quarters.values(), key=lambda q: (q.ticker, q.end))
    for q in out:
        q.summaries.sort(key=lambda s: s.taken)
    firms = {q.ticker for q in out}
    info = {"rows": n_rows, "rows_used": sum(len(q.summaries) for q in out), "rows_unreadable": unusable,
            "columns_missing": [c for c in OPTIONAL if c not in rows[0]],
            "firms_found": len(firms), "firms_missing": sorted(set(universe) - firms),
            "quarters": len(out), "quarters_with_results": sum(q.actual is not None for q in out),
            "first_quarter": str(min((q.end for q in out), default="-")),
            "last_quarter": str(max((q.end for q in out), default="-"))}
    return out, info


def _known_on(q: Quarter, day: date) -> Summary | None:
    """The latest monthly summary taken before `day`."""
    earlier = [s for s in q.summaries if s.taken < day]
    return earlier[-1] if earlier else None


def build_tasks(quarters: list[Quarter], start: date) -> tuple[list[Task], dict]:
    """(tasks, why quarters were left out)."""
    tasks, dropped = [], Counter()
    for q in quarters:
        if q.end < start:
            continue
        s = _known_on(q, q.end)
        if q.actual is None or q.announced is None:
            dropped["no result yet"] += 1
        elif q.announced <= q.end:
            dropped["announced before the quarter ended"] += 1
        elif s is None or (q.end - s.taken).days > MAX_AGE_DAYS:
            dropped["no recent estimate"] += 1
        else:
            tasks.append(Task(f"{q.ticker}-{q.end}-analysts", q.ticker, q.end, q.end, q.actual, s.median,
                              int(q.actual - s.median > ROUNDING), q.announced, s.median, target="analysts"))
    return sorted(tasks, key=lambda t: (t.as_of, t.ticker)), dict(dropped)


class ConsensusFeatures:
    def __init__(self, quarters: list[Quarter], tasks: list[Task], sec: FeatureBuilder):
        self.sec = sec
        self.quarters = {(q.ticker, q.end): q for q in quarters}
        self.past: dict[str, list[Task]] = defaultdict(list)
        for t in tasks:
            self.past[t.ticker].append(t)
        self.results = sorted((t.reported_on, t.ticker, t.label) for t in tasks)

    def build(self, t: Task) -> dict[str, float | None]:
        q = self.quarters[(t.ticker, t.period_end)]
        now = _known_on(q, t.as_of)
        before = _known_on(q, now.taken - timedelta(days=80))
        reported = [p for p in self.past[t.ticker] if p.reported_on < t.as_of and p.period_end < t.period_end
                    and (t.period_end - p.period_end).days <= 400]
        season = self.results[bisect_left(self.results, (t.as_of - timedelta(days=RECENT_DAYS),)):
                              bisect_left(self.results, (t.as_of,))]
        latest = {ticker: label for _, ticker, label in season}
        balance = None
        if now.analysts and now.raised is not None and now.lowered is not None:
            balance = (now.raised - now.lowered) / now.analysts
        fundamentals = (self.sec.build(t) if t.ticker in self.sec.eps
                        else {"eps_momentum": None, "sales_growth": None})
        return {
            "beat_record": statistics.fmean(p.label for p in reported[-4:]) if reported else None,
            "last_surprise": (_clip(scaled_change(reported[-1].target_eps, reported[-1].prior_year_eps), 0.5)
                              if reported else None),
            "revision": scaled_change(now.median, before.median) if before else None,
            "upgrade_balance": balance,
            "disagreement": (None if now.spread is None
                             else min(now.spread / max(abs(now.median), 0.05), 1.0)),
            "beat_breadth": statistics.fmean(latest.values()) if len(latest) >= 10 else None,
            "eps_momentum": fundamentals["eps_momentum"],
            "sales_growth": fundamentals["sales_growth"],
        }
