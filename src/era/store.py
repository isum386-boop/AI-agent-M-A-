"""Point-in-time document store: the anti-leakage guarantee lives HERE, in code.

An agent asking for documents "as of" a date gets only what was public before that date.
Prompt instructions like "ignore the future" are not enough; the data must not be visible.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path

from .config import DATA_DIR


class LeakageError(AssertionError):
    pass


def as_of_cutoff(as_of: date) -> datetime:
    """Information set = everything accepted before 00:00 UTC on the as_of date."""
    return datetime.combine(as_of, time.min, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Document:
    doc_id: str
    ticker: str
    kind: str
    period: str
    available_at: datetime
    path: Path
    url: str

    def text(self) -> str:
        return self.path.read_text()


class PointInTimeStore:
    def __init__(self, docs_dir: Path = DATA_DIR / "docs"):
        self.docs_dir = docs_dir
        self._cache: dict[str, list[Document]] = {}

    def _load(self, ticker: str) -> list[Document]:
        if ticker not in self._cache:
            manifest = self.docs_dir / ticker / "manifest.jsonl"
            docs = []
            if manifest.exists():
                for line in manifest.read_text().splitlines():
                    if not line:
                        continue
                    r = json.loads(line)
                    docs.append(Document(
                        doc_id=r["doc_id"], ticker=ticker, kind=r["kind"], period=r["period"],
                        available_at=datetime.fromisoformat(r["available_at"].replace("Z", "+00:00")),
                        path=self.docs_dir / ticker / r["path"], url=r.get("url", "")))
            self._cache[ticker] = sorted(docs, key=lambda d: d.available_at, reverse=True)
        return self._cache[ticker]

    def documents(self, ticker: str, as_of: date, kinds: set[str] | None = None,
                  limit: int | None = None) -> list[Document]:
        """Documents public strictly before `as_of`, newest first."""
        cutoff = as_of_cutoff(as_of)
        out = [d for d in self._load(ticker)
               if d.available_at < cutoff and (kinds is None or d.kind in kinds)]
        for d in out:  # belt and braces: fail loudly if the filter is ever broken
            if d.available_at >= cutoff:
                raise LeakageError(f"{d.doc_id} available {d.available_at} >= {cutoff}")
        return out[:limit] if limit else out
