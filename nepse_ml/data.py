# CSV loading for NEPSE daily files (Date, Open, High, Low, Close, Volume).

import csv
from datetime import datetime


def load_csv(path, close_col="Close"):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for raw in csv.DictReader(fh):
            try:
                rows.append({
                    "date": datetime.strptime(raw["Date"].strip(), "%Y-%m-%d").date(),
                    "close": float(raw[close_col].replace(",", "")),
                    "volume": float(raw.get("Volume", 0) or 0),
                })
            except (KeyError, ValueError):
                continue  # skip holiday placeholders and malformed rows
    rows.sort(key=lambda r: r["date"])
    return rows


def returns(rows, n=1):
    out = []
    for i in range(n, len(rows)):
        out.append((rows[i]["close"] - rows[i - n]["close"]) / rows[i - n]["close"])
    return out
