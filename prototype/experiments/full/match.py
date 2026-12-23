import csv
import json
from pathlib import Path

import numpy as np
from extract import answers, dump, gold
from scipy.optimize import linear_sum_assignment


def matches(i, mode, th=0.5):
    a = json.loads(Path(f"align/{i}.json").read_text("utf8"))
    t = a["texts"][mode]
    v = [a["candidates"].index(c) for c in t]
    s = np.array(a["score"])[v]
    ok = s >= th
    x, y = linear_sum_assignment(ok * (s + len(t) + 1), maximize=True)
    return (
        t,
        {int(j): int(k) for j, k in zip(x, y) if ok[j, k]},
        sum(a["support"][j] >= 0.5 for j in v),
    )


def stats(mode, th, idx):
    n = m = g = s = 0
    for i in idx:
        a, b, c = matches(i, mode, th)
        n += len(a)
        m += len(b)
        g += len(gold[i])
        s += c
    return dict(
        method=mode,
        threshold=th,
        extracted=n,
        matched=m,
        precision=m / n,
        recall=m / g,
        f1=2 * m / (n + g),
        grounded=s / n,
    )


if __name__ == "__main__":
    if not all(Path(f"align/{i}.json").exists() for i in answers):
        raise FileNotFoundError("Run align.py first")
    methods = ["sentence", "zero", "few", "two", "filter"]
    results = [stats(k, h, answers) for h in [0.5, 0.3, 0.7] for k in methods]
    with open("extraction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    winner = max(results[:5], key=lambda r: r["f1"])["method"]
    Path("winner.txt").write_text(winner)
    dump(Path("chosen.json"), {i: matches(i, winner)[0] for i in answers})
    print(winner)
