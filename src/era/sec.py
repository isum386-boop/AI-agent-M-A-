"""SEC EDGAR downloader. Free, official, and every filing carries its public timestamp.

Saves, per ticker:
  data/sec/<T>/companyfacts.json   XBRL facts (EPS history, with the date each value was filed)
  data/docs/<T>/<accession>.txt    cleaned text: 10-Q/10-K MD&A, 8-K earnings press releases
  data/docs/<T>/manifest.jsonl     one row per document, including `available_at`
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import date
from pathlib import Path

import warnings

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from .config import DATA_DIR

SEC_DATA = "https://data.sec.gov"
SEC_WWW = "https://www.sec.gov"
MAX_CHARS = {"10-Q": 60_000, "10-K": 60_000, "8-K-earnings": 40_000}


class SecClient:
    def __init__(self, user_agent: str | None = None, min_interval: float = 0.12):
        ua = user_agent or os.environ.get("SEC_USER_AGENT", "")
        if "@" not in ua:
            raise RuntimeError("Set SEC_USER_AGENT in .env to 'Your Name your@email.com' (SEC rule).")
        self.s = requests.Session()
        self.s.headers["User-Agent"] = ua
        self.min_interval = min_interval  # SEC limit is 10 requests/second
        self._last = 0.0

    def get(self, url: str) -> requests.Response:
        for attempt in range(5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.s.get(url, timeout=30)
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()
        return r

    def json(self, url: str):
        return self.get(url).json()


def cik_map(client: SecClient, data_dir: Path = DATA_DIR) -> dict[str, int]:
    path = data_dir / "sec" / "tickers.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(client.json(f"{SEC_WWW}/files/company_tickers.json")))
    raw = json.loads(path.read_text())
    return {v["ticker"].upper(): int(v["cik_str"]) for v in raw.values()}


def _all_filings(client: SecClient, cik: int, since: date) -> list[dict]:
    sub = client.json(f"{SEC_DATA}/submissions/CIK{cik:010d}.json")
    blocks = [sub["filings"]["recent"]]
    for extra in sub["filings"].get("files", []):  # older filings live in paged files
        if date.fromisoformat(extra["filingTo"]) >= since:
            blocks.append(client.json(f"{SEC_DATA}/submissions/{extra['name']}"))
    rows = []
    for b in blocks:
        for i in range(len(b["accessionNumber"])):
            rows.append({k: b[k][i] for k in
                         ("accessionNumber", "filingDate", "acceptanceDateTime", "form",
                          "items", "primaryDocument", "reportDate")})
    return [r for r in rows if date.fromisoformat(r["filingDate"]) >= since]


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


_MDA_HEADING = re.compile(
    r"item\s*[27]\s*[.:]?\s*management[’'`]?s\s+discussion\s+and\s+analysis", re.I)
_MDA_END = re.compile(r"item\s*(?:7a|3)\s*[.:]?\s*quantitative\s+and\s+qualitative", re.I)
_MDA_ANY = re.compile(r"management[’'`]?s\s+discussion\s+and\s+analysis", re.I)
_MDA_END_ANY = re.compile(r"(?:quantitative\s+and\s+qualitative\s+disclosures?|"
                          r"consolidated\s+financial\s+statements\s*\n)", re.I)


def extract_mda(text: str) -> str:
    """The MD&A (Item 7 in a 10-K, Item 2 in a 10-Q) is where management explains results.
    Anchor on the 'Item N.' heading, not bare mentions (boilerplate cites MD&A early on).
    The first heading is usually the table of contents, so take the longest closed section."""
    best = _longest_section(_MDA_HEADING, _MDA_END, text)
    if len(best) >= 3_000:
        return best
    # Banks (e.g. JPM) put only a cross-reference under Item 2 and print the real MD&A
    # elsewhere under its own title. Fall back to bare mentions, then to the whole text.
    return _longest_section(_MDA_ANY, _MDA_END_ANY, text) or best or text


def _longest_section(start_re, end_re, text: str) -> str:
    best = ""
    for m in start_re.finditer(text):
        end = end_re.search(text, m.end())
        if end and end.start() - m.start() > len(best):
            best = text[m.start(): end.start()]
    return best


def _earnings_exhibit(client: SecClient, cik: int, acc: str) -> str | None:
    idx = client.json(f"{SEC_WWW}/Archives/edgar/data/{cik}/{acc.replace('-', '')}/index.json")
    names = [i["name"] for i in idx["directory"]["item"]]
    ex = [n for n in names if re.search(r"ex[-_]?99", n, re.I) and n.lower().endswith((".htm", ".html"))]
    return sorted(ex)[0] if ex else None


def download_ticker(client: SecClient, ticker: str, since: date, data_dir: Path = DATA_DIR,
                    log=print) -> int:
    ticker = ticker.upper()
    cik = cik_map(client, data_dir)[ticker]
    sec_dir, doc_dir = data_dir / "sec" / ticker, data_dir / "docs" / ticker
    sec_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)

    (sec_dir / "companyfacts.json").write_text(
        json.dumps(client.json(f"{SEC_DATA}/api/xbrl/companyfacts/CIK{cik:010d}.json")))

    manifest = doc_dir / "manifest.jsonl"
    have = set()
    if manifest.exists():
        have = {json.loads(l)["doc_id"] for l in manifest.read_text().splitlines() if l}

    new = 0
    for f in _all_filings(client, cik, since):
        acc, form = f["accessionNumber"], f["form"]
        if acc in have:
            continue
        if form in ("10-Q", "10-K"):
            kind, fname = form, f["primaryDocument"]
        elif form == "8-K" and "2.02" in (f["items"] or ""):  # Item 2.02 = results of operations
            kind, fname = "8-K-earnings", _earnings_exhibit(client, cik, acc)
            if not fname:
                continue
        else:
            continue
        url = f"{SEC_WWW}/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{fname}"
        text = html_to_text(client.get(url).text)
        if kind != "8-K-earnings":
            text = extract_mda(text)
        truncated = len(text) > MAX_CHARS[kind]
        text = text[:MAX_CHARS[kind]]
        (doc_dir / f"{acc}.txt").write_text(text)
        row = {"doc_id": acc, "ticker": ticker, "kind": kind, "period": f["reportDate"],
               "filed_date": f["filingDate"], "available_at": f["acceptanceDateTime"],
               "url": url, "path": f"{acc}.txt", "chars": len(text), "truncated": truncated}
        with manifest.open("a") as m:
            m.write(json.dumps(row) + "\n")
        new += 1
        log(f"  {ticker} {kind:13} {f['filingDate']}  {acc}")
    return new
