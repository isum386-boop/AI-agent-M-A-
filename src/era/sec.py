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
import warnings
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from .config import DATA_DIR

SEC_DATA = "https://data.sec.gov"
SEC_WWW = "https://www.sec.gov"
MAX_CHARS = {"10-Q": 60_000, "10-K": 60_000, "8-K-earnings": 40_000, "8-K-update": 40_000}
MIN_MDA = 3_000        # shorter than this is a cross-reference, not the MD&A itself
MIN_RELEASE = 5_000    # shorter 8-Ks are pre-announcements (e.g. a one-off charge), not results

# Holding-company reorganisations start a new SEC record; the history sits under the old one.
PREDECESSOR_CIK = {"XOM": 34088}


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
            if r.status_code in (429, 500, 502, 503, 504):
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


_BLOCK_TAGS = ["p", "div", "tr", "br", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6"]


def html_to_text(html: str) -> str:
    """Text with one line per paragraph and one line per TABLE ROW.

    Filings split words across inline tags ("QU" + "ANTITATIVE"), so inline tags must be
    joined with nothing; only block tags end a line and only cells add a space.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for node in soup.find_all(string=True):  # source line-wrapping is not a line break
        if "\n" in node:
            node.replace_with(node.replace("\n", " "))
    for tag in soup.find_all(["td", "th"]):
        tag.append(" ")
    # Paragraphs inside a table cell must not break the row apart.
    in_cell = {id(t) for c in soup.find_all(["td", "th"]) for t in c.find_all(_BLOCK_TAGS)}
    for tag in soup.find_all(_BLOCK_TAGS):
        if id(tag) in in_cell and tag.name not in ("tr", "table"):
            tag.append(" ")
        elif tag.name == "br":
            tag.replace_with("\n")
        else:
            tag.insert(0, "\n")
            tag.append("\n")
    text = re.sub(r"[ \t\xa0\u200b]+", " ", soup.get_text(""))
    text = re.sub(r"\$ (?=[\d(])", "$", text)
    return re.sub(r" *\n[ \n]*", "\n", text).strip()


_MDA = r"management[’'`]?s\s+discussion\s+and\s+analysis"
_MDA_HEADING = re.compile(rf"^\W*(?:part\s+i+\W+)?(?:item\s*[27]\W*)?{_MDA}", re.I | re.M)
_MDA_END = re.compile(r"^\W*(?:item\s*(?:7a|3)\W*)?quantitative\s+and\s+qualitative\s+disc"
                      r"|^\W*item\s*(?:8|4)\W*(?:financial\s+statements|controls)", re.I | re.M)
_REVIEW = re.compile(r"^\W*(?:financial\s+review|executive\s+(?:overview|summary)|overview"
                     r"|introduction)\W*$", re.I | re.M)


def extract_mda(text: str) -> str:
    """The MD&A (Item 7 in a 10-K, Item 2 in a 10-Q) is where management explains results.

    Headings count only at the start of a line: boilerplate cites "Management's Discussion"
    and "Quantitative and Qualitative Disclosures" mid-sentence. The first heading is
    usually the table of contents, so take the longest section.
    """
    best = _longest_section(_MDA_HEADING, _MDA_END, text)
    if len(best) >= MIN_MDA:
        return best
    # Some banks print only a cross-reference under Item 2 and start the real discussion
    # under its own title ("Overview") further on, past the table of contents.
    for m in _REVIEW.finditer(text, min(6_000, len(text) // 10)):
        if len(text) - m.start() >= MIN_MDA:
            return text[m.start():]
    # Others print it last, with no "Item 7A" heading after it (e.g. CVX).
    heads = [m.start() for m in _MDA_HEADING.finditer(text) if len(text) - m.start() >= MIN_MDA]
    return text[heads[-1]:] if heads else best or text


def _longest_section(start_re, end_re, text: str) -> str:
    best = ""
    for m in start_re.finditer(text):
        end = end_re.search(text, m.end())
        if end and end.start() - m.start() > len(best):
            best = text[m.start(): end.start()]
    return best.strip()


def _filing_documents(client: SecClient, cik: int, acc: str) -> list[tuple[str, str]]:
    """(type, filename) for each file in a filing, e.g. ("EX-99.1", "q3fy27pr.htm").

    File NAMES are free text (exhibit991.htm, q3fy27pr.htm, ...), so matching on them
    silently missed the press releases of 27 of 50 firms. The filing index states the type.
    """
    html = client.get(f"{SEC_WWW}/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{acc}-index.html").text
    out = []
    for tr in BeautifulSoup(html, "lxml").select("table.tableFile tr"):
        tds = tr.find_all("td")
        if len(tds) >= 4 and tds[2].find("a"):
            out.append((tds[3].get_text(strip=True).upper(), tds[2].find("a").get_text(strip=True)))
    return out


def _exhibit(client: SecClient, cik: int, acc: str, prefix: str) -> str | None:
    return next((n for t, n in _filing_documents(client, cik, acc)
                 if t.startswith(prefix) and n.lower().endswith((".htm", ".html", ".txt"))), None)


def merge_facts(new: dict, old: dict) -> dict:
    """Add a predecessor's EPS and share-count history to its successor's."""
    for concept, body in old["facts"].get("us-gaap", {}).items():
        if "PerShare" not in concept and "NumberOfDiluted" not in concept:
            continue
        units = new["facts"].setdefault("us-gaap", {}).setdefault(concept, {"units": {}})["units"]
        for unit, entries in body["units"].items():
            units[unit] = entries + units.get(unit, [])
    return new


def download_facts(client: SecClient, ticker: str, data_dir: Path = DATA_DIR) -> None:
    facts = client.json(f"{SEC_DATA}/api/xbrl/companyfacts/CIK{cik_map(client, data_dir)[ticker]:010d}.json")
    if ticker in PREDECESSOR_CIK:
        facts = merge_facts(facts, client.json(
            f"{SEC_DATA}/api/xbrl/companyfacts/CIK{PREDECESSOR_CIK[ticker]:010d}.json"))
    path = data_dir / "sec" / ticker / "companyfacts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(facts))


def download_ticker(client: SecClient, ticker: str, since: date, data_dir: Path = DATA_DIR,
                    log=print) -> int:
    ticker = ticker.upper()
    ciks = [cik_map(client, data_dir)[ticker]]
    if ticker in PREDECESSOR_CIK:
        ciks.append(PREDECESSOR_CIK[ticker])
    doc_dir = data_dir / "docs" / ticker
    doc_dir.mkdir(parents=True, exist_ok=True)
    download_facts(client, ticker, data_dir)

    manifest = doc_dir / "manifest.jsonl"
    have = set()
    if manifest.exists():
        have = {json.loads(l)["doc_id"] for l in manifest.read_text().splitlines() if l}

    new = 0
    for cik, f in [(c, f) for c in ciks for f in _all_filings(client, c, since)]:
        acc, form = f["accessionNumber"], f["form"]
        if acc in have:
            continue
        base = f"{SEC_WWW}/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
        if form in ("10-Q", "10-K"):
            kind, fname = form, f["primaryDocument"]
        elif form == "8-K" and "2.02" in (f["items"] or ""):  # Item 2.02 = results of operations
            kind, fname = "8-K-earnings", _exhibit(client, cik, acc, "EX-99")
            if not fname:
                log(f"  {ticker} 8-K {f['filingDate']} {acc}: no press release attached, skipped")
                continue
        else:
            continue
        url = f"{base}/{fname}"
        text = html_to_text(client.get(url).text)
        if form == "8-K":
            if len(text) < MIN_RELEASE:
                kind = "8-K-update"
        else:
            text = extract_mda(text)
            if form == "10-K" and len(text) < MIN_MDA:  # MD&A incorporated from the annual report
                ex13 = _exhibit(client, cik, acc, "EX-13")
                if ex13:
                    url = f"{base}/{ex13}"
                    text = extract_mda(html_to_text(client.get(url).text))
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
