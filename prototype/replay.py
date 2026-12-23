"""Recompute the original pilot and end-to-end macro-F1 without ML packages."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "reports"


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score(data):
    result = 0
    for label in ("SUPPORTED", "REFUTED"):
        tp = sum(r["gold"] == r["label"] == label for r in data)
        denominator = sum(
            int(r["gold"] == label) + int(r["label"] == label) for r in data
        )
        result += tp / max(1, denominator)
    return result


def run():
    for original in [True, False]:
        records = rows("original_decisions.csv" if original else "verdicts.csv")
        for s in rows("original_summary.csv" if original else "end.csv"):
            a = [
                r
                for r in records
                if r["mode"] == s["mode"]
                and r.get("source") == s.get("source")
                and r["gold"] != "unknown"
            ]
            ids = {(r.get("answer"), r.get("idx"), r.get("id")) for r in a}
            correct = sum(r["label"] == r["gold"] for r in a)
            wrong = sum(r["label"] not in (r["gold"], "NEI") for r in a)
            f = score(a)
            if (
                len(a) != len(ids)
                or len(a) != (200 if original else 595)
                or correct != int(s["correct"])
                or wrong != int(s["wrong"])
                or abs(f - float(s["macro_f1"])) > 0.000006
            ):
                raise ValueError(s)
            print(
                f"{s.get('source', 'pilot'):8} {s['mode']:16} n={len(a)} correct={correct:3} wrong={wrong:3} macro-F1={f:.5f}"
            )


if __name__ == "__main__":
    run()
