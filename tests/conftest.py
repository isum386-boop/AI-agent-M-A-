import json

import pytest


def entry(start, end, val, filed, form="10-Q", accn=None):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form,
            "accn": accn or f"acc-{filed}"}


def facts_from(eps, shares=()):
    gaap = {"EarningsPerShareDiluted": {"units": {"USD/shares": list(eps)}}}
    if shares:
        gaap["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": list(shares)}}
    return {"facts": {"us-gaap": gaap}}


@pytest.fixture
def facts():
    """Two years of quarters for a fake firm. Each 2023 filing reprints its 2022 comparative."""
    return facts_from([
        entry("2022-01-01", "2022-03-31", 1.00, "2022-05-01"),
        entry("2022-04-01", "2022-06-30", 1.10, "2022-08-01"),
        entry("2022-07-01", "2022-09-30", 1.20, "2022-11-01"),
        entry("2023-01-01", "2023-03-31", 1.30, "2023-05-01"),
        entry("2022-01-01", "2022-03-31", 1.00, "2023-05-01"),
        entry("2023-04-01", "2023-06-30", 1.00, "2023-08-01"),
        entry("2022-04-01", "2022-06-30", 1.10, "2023-08-01"),
        entry("2023-07-01", "2023-09-30", 1.50, "2023-11-01"),
        entry("2022-07-01", "2022-09-30", 1.20, "2023-11-01"),
        # six-month year-to-date figure: must be ignored (not a quarter)
        entry("2023-01-01", "2023-06-30", 2.30, "2023-08-01"),
    ])


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "docs" / "FAKE"
    d.mkdir(parents=True)
    rows = [("a1", "2023-02-01T21:00:00.000Z", "8-K-earnings"),
            ("a2", "2023-03-30T12:00:00.000Z", "10-K"),
            ("a3", "2023-03-31T15:00:00.000Z", "8-K-earnings"),   # on as_of day -> excluded
            ("a4", "2023-05-01T21:00:00.000Z", "10-Q")]           # future -> excluded
    with (d / "manifest.jsonl").open("w") as f:
        for acc, ts, kind in rows:
            (d / f"{acc}.txt").write_text(f"text of {acc}")
            f.write(json.dumps({"doc_id": acc, "kind": kind, "period": "", "filed_date": ts[:10],
                                "available_at": ts, "path": f"{acc}.txt"}) + "\n")
    return tmp_path / "docs"
