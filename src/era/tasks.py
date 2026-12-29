"""Prediction tasks built from SEC XBRL EPS data.

Target (needs no paid data): will quarter q's diluted EPS beat the same quarter last year?
Comparing with the same quarter removes seasonality.
Upgrade path: with I/B/E/S via WRDS, swap the target for "beat analyst consensus".

Three rules keep the labels honest:
  1. Like for like. The label compares q with the prior-year figure printed in the SAME
     filing. Comparing two first-reported figures breaks at every stock split: NVDA's
     Q2 FY25 EPS "fell" from 2.48 to 0.67 because of a 10-for-1 split, when it rose from 0.25.
  2. Point in time. What the models see is what was on file before as_of, restated to the
     share basis in force on that date.
  3. as_of is the quarter's last day, before its results exist. Asserted, not assumed.

Q4 is never filed as a quarter: it is derived as full year minus nine months (`derived`).
"""
from __future__ import annotations

import calendar
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path

from .store import LeakageError

EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic")
SHARES_CONCEPT = "WeightedAverageNumberOfDilutedSharesOutstanding"
QUARTER, NINE_MONTHS, YEAR = (80, 100), (245, 290), (350, 380)  # period lengths in days

MAX_FILING_LAG = 150  # days; later means the original filing isn't in XBRL, so its date is wrong
MAX_BASIS_GAP = 40.0  # $; a bigger gap is merger accounting (Linde 2018), not performance


@dataclass(frozen=True)
class EpsObs:
    ticker: str
    period_start: date
    period_end: date
    eps: float                        # first-reported value
    filed: date
    accn: str
    comparative: float | None = None  # same quarter last year, as printed in this filing
    basis: float = 1.0                # cumulative split factor in force when filed
    derived: bool = False             # Q4 = full year - nine months


@dataclass(frozen=True)
class Task:
    task_id: str
    ticker: str
    as_of: date
    period_end: date
    target_eps: float | None      # None until reported (live forecasts)
    prior_year_eps: float | None  # like-for-like comparator that defines the label
    label: int | None             # 1 = EPS up year-on-year
    reported_on: date | None      # when the target EPS first appeared in a 10-Q/10-K
    known_prior_eps: float | None = None  # prior-year EPS as the analyst saw it at as_of
    derived: bool = False
    target: str = "last_year"  # or "analysts": licensed data, never sent to an AI model

    def to_json(self) -> dict:
        return {k: (v.isoformat() if isinstance(v, date) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: dict) -> "Task":
        conv = {k: date.fromisoformat(d[k]) if d[k] else None
                for k in ("as_of", "period_end", "reported_on")}
        return cls(**{**d, **conv})


def quarter_of(d: date) -> str:
    """Calendar quarter a fiscal period mostly covers (a quarter ending 5 Oct is Q3)."""
    mid = d - timedelta(days=45)
    return f"{mid.year}Q{(mid.month - 1) // 3 + 1}"


# ---------------------------------------------------------------- reading XBRL

def _entries(facts: dict, concept: str, unit: str, days: tuple[int, int]) -> list[dict]:
    out = []
    for e in facts.get("facts", {}).get("us-gaap", {}).get(concept, {}).get("units", {}).get(unit, []):
        if e.get("form") not in ("10-Q", "10-K") or "start" not in e:
            continue
        start, end = date.fromisoformat(e["start"]), date.fromisoformat(e["end"])
        if days[0] <= (end - start).days <= days[1]:
            out.append({"start": start, "end": end, "val": float(e["val"]),
                        "filed": date.fromisoformat(e["filed"]), "accn": e["accn"]})
    return out


def _first_reported(entries: list[dict]) -> dict[date, dict]:
    first: dict[date, dict] = {}
    for e in entries:
        if e["end"] not in first or e["filed"] < first[e["end"]]["filed"]:
            first[e["end"]] = e
    return first


def _year_before(end: date, candidates, tol: int = 15):
    """The candidate closest to one year before `end`, or None."""
    near = [c for c in candidates if abs((end - c).days - 365) <= tol]
    return min(near, key=lambda c: abs((end - c).days - 365)) if near else None


def _with_comparatives(entries: list[dict]) -> dict[date, dict]:
    """First-reported entry per period, plus the prior-year figure from the same filing."""
    by_filing: dict[str, dict[date, float]] = defaultdict(dict)
    for e in entries:
        by_filing[e["accn"]][e["end"]] = e["val"]
    out = {}
    for end, e in _first_reported(entries).items():
        prior_end = _year_before(end, by_filing[e["accn"]])
        out[end] = {**e, "comparative": by_filing[e["accn"]][prior_end] if prior_end else None}
    return out


def _snap_split(ratio: float) -> float:
    """Turn a share-count ratio into a split factor; ordinary restatements snap to 1."""
    if not 1 / 60 <= ratio <= 60:
        return 1.0  # not a split (e.g. a shell company before a merger)
    if ratio >= 1.4:
        return round(ratio * 2) / 2
    if ratio <= 0.7:
        return 1 / round(1 / ratio) if round(1 / ratio) >= 2 else 1.0
    return 1.0


def _snap_eps_split(before: float, after: float) -> float:
    """Split factor implied by one EPS figure printed twice. EPS is rounded to a cent, so
    only accept a near-whole ratio on a figure big enough to measure it."""
    if not after or abs(before) < 0.3 or abs(after) < 0.05:
        return 1.0
    k = before / after
    tol = 0.02 + 0.01 / min(abs(before), abs(after))
    return float(round(k)) if k >= 1.9 and abs(k - round(k)) / k <= tol else 1.0


def split_basis(facts: dict) -> list[tuple[date, float]]:
    """[(date filed, cumulative split factor)].

    After a split, filings reprint last year's figures on the new basis, so
    (share count for last year, as reprinted) / (same count, as first reported) is the split.
    Firms that don't tag a total share count (e.g. GOOGL) fall back to reprinted EPS.
    """
    gaap = facts.get("facts", {}).get("us-gaap", {})
    concept = next((c for c in EPS_CONCEPTS if c in gaap), EPS_CONCEPTS[0])
    shares = [_with_comparatives(_entries(facts, SHARES_CONCEPT, "shares", d)) for d in (QUARTER, YEAR)]
    covered = {e["filed"] for t in shares for e in t.values()}
    eps = [_with_comparatives(_entries(facts, concept, "USD/shares", d)) for d in (QUARTER, YEAR)]
    tables = [(t, "shares") for t in shares] + [(t, "eps") for t in eps]
    steps = sorted(((e["filed"], end, table, kind) for table, kind in tables
                    for end, e in table.items()
                    if kind == "shares" or e["filed"] not in covered), key=lambda s: s[:2])
    points: dict[date, float] = {}
    current = 1.0
    for filed, end, table, kind in steps:
        prior_end = _year_before(end, table)
        prior, now = table.get(prior_end), table[end]["comparative"]
        if prior and prior["val"] and now:
            factor = (_snap_split(now / prior["val"]) if kind == "shares"
                      else _snap_eps_split(prior["val"], now))
            if prior["filed"] in points:  # basis now = split since then x basis then
                current = factor * points[prior["filed"]]
        points[filed] = current
    return sorted(points.items())


def _basis_on(points: list[tuple[date, float]], when: date) -> float:
    """Split factor in force for a filing made on `when`."""
    out = 1.0
    for filed, b in points:
        if filed <= when:
            out = b
    return out


def quarterly_eps(facts: dict, ticker: str) -> list[EpsObs]:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    concept = next((c for c in EPS_CONCEPTS if c in gaap), None)
    if concept is None:
        return []
    points = split_basis(facts)
    quarters = _with_comparatives(_entries(facts, concept, "USD/shares", QUARTER))
    out = {end: EpsObs(ticker, e["start"], end, e["val"], e["filed"], e["accn"], e["comparative"],
                       _basis_on(points, e["filed"]))
           for end, e in quarters.items()}
    for obs in _derived_q4(facts, concept, ticker, points):
        out.setdefault(obs.period_end, obs)  # a directly reported Q4 wins
    return sorted(out.values(), key=lambda o: o.period_end)


def _derived_q4(facts: dict, concept: str, ticker: str, points) -> list[EpsObs]:
    years = _with_comparatives(_entries(facts, concept, "USD/shares", YEAR))
    nines = {e["start"]: e for e in
             _with_comparatives(_entries(facts, concept, "USD/shares", NINE_MONTHS)).values()}
    out = []
    for end, fy in years.items():
        nine = nines.get(fy["start"])
        if not nine or nine["filed"] > fy["filed"]:
            continue
        # If a split fell between the Q3 and annual filings, put both on the later basis.
        rescale = _basis_on(points, nine["filed"]) / _basis_on(points, fy["filed"])
        comparative = None
        if fy["comparative"] is not None and nine["comparative"] is not None:
            comparative = round(fy["comparative"] - nine["comparative"] * rescale, 2)
        out.append(EpsObs(ticker, nine["end"] + timedelta(days=1), end,
                          round(fy["val"] - nine["val"] * rescale, 2), fy["filed"], fy["accn"],
                          comparative, _basis_on(points, fy["filed"]), derived=True))
    return out


# ---------------------------------------------------------------- building tasks

def eps_known_as_of(history: list[EpsObs], as_of: date) -> list[EpsObs]:
    """EPS on file before as_of, restated to the share basis of the latest such filing."""
    known = [o for o in history if o.filed < as_of]
    if not known:
        return []
    now = max(known, key=lambda o: o.filed).basis
    return [replace(o, eps=round(o.eps * o.basis / now, 2), basis=now) for o in known]


def _known_prior(history: list[EpsObs], period_end: date, as_of: date) -> float | None:
    known = {o.period_end: o.eps for o in eps_known_as_of(history, as_of)}
    prior_end = _year_before(period_end, known)
    return known[prior_end] if prior_end else None


def _label(o: EpsObs, history: list[EpsObs]) -> tuple[float, int] | None:
    """(like-for-like prior-year EPS, 1 if EPS rose)."""
    prior = o.comparative
    if prior is None:  # no comparative printed: use last year's figure on this filing's basis
        by_end = {p.period_end: p for p in history if p.filed < o.filed}
        prior_end = _year_before(o.period_end, by_end)
        if prior_end is None:
            return None
        p = by_end[prior_end]
        prior = round(p.eps * p.basis / o.basis, 2)
    return prior, int(o.eps > prior)


def build_tasks(history: list[EpsObs], start: date, end: date) -> list[Task]:
    tasks = []
    for o in history:
        if not start <= o.period_end <= end:
            continue
        as_of = o.period_end
        known, labelled = _known_prior(history, o.period_end, as_of), _label(o, history)
        if known is None or labelled is None:
            continue
        if o.filed <= as_of:
            raise LeakageError(f"{o.ticker} {o.period_end}: target filed {o.filed} <= as_of")
        prior, label = labelled
        if (o.filed - o.period_end).days > MAX_FILING_LAG or abs(known - prior) > MAX_BASIS_GAP:
            continue
        tasks.append(Task(f"{o.ticker}-{o.period_end}", o.ticker, as_of, o.period_end,
                          o.eps, prior, label, o.filed, known, o.derived))
    return tasks


def upcoming_task(history: list[EpsObs], today: date, horizon_days: int = 45) -> Task | None:
    """The firm's next unreported quarter, if it ends within `horizon_days` of today."""
    if len(history) < 5:
        return None
    last = history[-1].period_end
    base = min((o.period_end for o in history), key=lambda d: abs((last - d).days - 274))
    if abs((last - base).days - 274) > 25:  # three quarters back = next quarter, a year ago
        return None
    month_end = base.day == calendar.monthrange(base.year, base.month)[1]
    period_end = (date(base.year + 1, base.month, calendar.monthrange(base.year + 1, base.month)[1])
                  if month_end else base + timedelta(days=364))
    known = _known_prior(history, period_end, today)
    if known is None or not -75 <= (period_end - today).days <= horizon_days:
        return None
    return Task(f"{history[0].ticker}-{period_end}", history[0].ticker, today, period_end,
                None, None, None, None, known)


def resolve_task(task: Task, history: list[EpsObs]) -> Task:
    """Fill in the outcome of a live task once the quarter has been filed."""
    hits = [o for o in history if abs((o.period_end - task.period_end).days) <= 10 and o.filed > task.as_of]
    labelled = _label(hits[0], history) if hits else None
    if labelled is None:
        return task
    return replace(task, target_eps=hits[0].eps, prior_year_eps=labelled[0], label=labelled[1],
                   reported_on=hits[0].filed, derived=hits[0].derived)


def spread_order(tasks: list[Task]) -> list[Task]:
    """A fixed pseudo-random order that takes one task from each quarter in turn, so stopping
    anywhere leaves an even spread over time."""
    def h(s: str) -> str:
        return hashlib.sha256(s.encode()).hexdigest()
    by_q: dict[str, list[Task]] = defaultdict(list)
    for t in sorted(tasks, key=lambda t: h(t.task_id)):
        by_q[quarter_of(t.period_end)].append(t)
    ranked = [(i, h(q), t) for q, ts in by_q.items() for i, t in enumerate(ts)]
    return [t for _, _, t in sorted(ranked, key=lambda r: r[:2])]


def spread_sample(tasks: list[Task], limit: int) -> list[Task]:
    """`limit` tasks spread evenly over quarters.

    Taking the first N in date order would put a whole pilot in one quarter. The order is
    fixed, so raising the limit later extends the earlier sample (and reuses its cache).
    """
    return spread_order(tasks)[:limit] if limit and limit < len(tasks) else tasks


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(t.to_json()) + "\n" for t in tasks))


def load_tasks(path: Path) -> list[Task]:
    return [Task.from_json(json.loads(l)) for l in path.read_text().splitlines() if l]
