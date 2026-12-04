import json
from datetime import date

import pytest


def _eps(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "accn": f"acc-{end}-{filed}"}


@pytest.fixture
def facts():
    """Two years of quarters for a fake firm, including a later restatement and a YTD figure."""
    e = [
        _eps("2022-01-01", "2022-03-31", 1.00, "2022-05-01"),
        _eps("2022-04-01", "2022-06-30", 1.10, "2022-08-01"),
        _eps("2022-07-01", "2022-09-30", 1.20, "2022-11-01"),
        _eps("2023-01-01", "2023-03-31", 1.30, "2023-05-01"),
        _eps("2023-04-01", "2023-06-30", 1.00, "2023-08-01"),
        _eps("2023-07-01", "2023-09-30", 1.50, "2023-11-01"),
        # restatement of Q1 2022 filed a year later: must be IGNORED (not first-reported)
        _eps("2022-01-01", "2022-03-31", 9.99, "2023-05-01"),
        # six-month year-to-date figure: must be ignored (not a quarter)
        _eps("2023-01-01", "2023-06-30", 2.30, "2023-08-01"),
    ]
    return {"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": e}}}}}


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
