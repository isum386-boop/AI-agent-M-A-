"""Prediction tasks built from SEC XBRL EPS data.

Target (works without paid data): will quarter q's diluted EPS beat the same quarter last
year? Seasonal year-on-year comparison removes seasonality.
Upgrade path: with I/B/E/S via WRDS, swap the target for "beat analyst consensus".

Point-in-time rules:
  - each EPS value is its FIRST reported figure (earliest filing), never a later restatement
  - as_of = the quarter's period-end date, before results are public
  - asserted: the target is reported strictly after as_of
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

from .store import LeakageError

EPS_CONCEPTS = ("EarningsPerShareDiluted", "EarningsPerShareBasic")


@dataclass(frozen=True)
class EpsObs:
    ticker: str
    period_start: date
    period_end: date
    eps: float
    filed: date
    accn: str


@dataclass(frozen=True)
class Task:
    task_id: str
    ticker: str
    as_of: date
    period_end: date
    target_eps: float
    prior_year_eps: float
    label: int           # 1 = EPS up year-on-year
    reported_on: date    # when the target EPS first appeared in a filing

    def to_json(self) -> dict:
        return {k: (v.isoformat() if isinstance(v, date) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: dict) -> "Task":
        conv = {k: date.fromisoformat(d[k]) for k in ("as_of", "period_end", "reported_on")}
        return cls(**{**d, **conv})


def quarterly_eps(companyfacts: dict, ticker: str) -> list[EpsObs]:
    gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    concept = next((c for c in EPS_CONCEPTS if c in gaap), None)
    if concept is None:
        return []
    first: dict[date, EpsObs] = {}
    for e in gaap[concept]["units"].get("USD/shares", []):
        if e.get("form") not in ("10-Q", "10-K") or "start" not in e:
            continue
        start, end = date.fromisoformat(e["start"]), date.fromisoformat(e["end"])
        if not 80 <= (end - start).days <= 100:  # quarterly duration only
            continue
        obs = EpsObs(ticker, start, end, float(e["val"]), date.fromisoformat(e["filed"]), e["accn"])
        if end not in first or obs.filed < first[end].filed:
            first[end] = obs  # keep the first-reported value
    return sorted(first.values(), key=lambda o: o.period_end)


def eps_known_as_of(history: list[EpsObs], as_of: date) -> list[EpsObs]:
    return [o for o in history if o.filed < as_of]


def build_tasks(history: list[EpsObs], start: date, end: date) -> list[Task]:
    tasks = []
    for o in history:
        if not start <= o.period_end <= end:
            continue
        as_of = o.period_end
        prior = [p for p in history
                 if abs((o.period_end - p.period_end).days - 365) <= 15 and p.filed < as_of]
        if not prior:
            continue
        if o.filed <= as_of:
            raise LeakageError(f"{o.ticker} {o.period_end}: target filed {o.filed} <= as_of")
        p = prior[0]
        tasks.append(Task(f"{o.ticker}-{o.period_end}", o.ticker, as_of, o.period_end,
                          o.eps, p.eps, int(o.eps > p.eps), o.filed))
    return tasks


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(t.to_json()) + "\n" for t in tasks))


def load_tasks(path: Path) -> list[Task]:
    return [Task.from_json(json.loads(l)) for l in path.read_text().splitlines() if l]
