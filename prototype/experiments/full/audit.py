import csv
from collections import Counter
from pathlib import Path

import numpy as np
from match import answers, gold, matches

groups = []
examples = []
for i in answers:
    g = [x for x, y in gold[i]]
    out = []
    for mode in ["few", "two"]:
        t, pairs, _ = matches(i, mode)
        out.extend([len(t), len(pairs)])
        if mode == "few":
            for j, c in enumerate(t):
                k = pairs.get(j)
                examples.append([i, c, g[k] if k != None else "", k != None])
    groups.append([len(g), *out])
with open("pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["answer", "extracted", "matched_reference", "match"])
    w.writerows(examples)
rng = np.random.default_rng(42)
weights = rng.multinomial(79, np.ones(79) / 79, size=10000)
g, a, b, c, d = (weights @ np.array(groups)).T
print(
    "F1 few minus two", np.quantile(2 * b / (g + a) - 2 * d / (g + c), [0.025, 0.975])
)


def rows(source):
    return [
        r
        for r in csv.DictReader(open("details.csv", encoding="utf-8-sig"))
        if r["mode"] == "hybrid" and r["source"] == source and r["gold"] != "unknown"
    ]


def boot(a):
    s = 0
    for label in ("SUPPORTED", "REFUTED"):
        m = weights @ np.array(
            [
                [
                    sum(
                        r["gold"] == label and r["label"] == label
                        for r in a
                        if int(r["answer"]) == i
                    ),
                    sum(
                        int(r["gold"] == label) + int(r["label"] == label)
                        for r in a
                        if int(r["answer"]) == i
                    ),
                ]
                for i in answers
            ]
        )
        s += m[:, 0] / np.maximum(1, m[:, 1])
    return s


if Path("details.csv").exists():
    a, b = rows("oracle"), rows("few")
    print("F1 few minus oracle", np.quantile(boot(b) - boot(a), [0.025, 0.975]))
    print(
        Counter(
            (r["gold"] == r["label"], q["matched"], q["gold"] == q["label"])
            for r, q in zip(a, b)
        )
    )
    print("Same references only")
    from sklearn.metrics import f1_score

    for arr in [a, b]:
        u = [r for r, q in zip(arr, b) if int(q["matched"])]
        print(
            len(u),
            f1_score(
                [r["gold"] for r in u],
                [r["label"] for r in u],
                labels=["SUPPORTED", "REFUTED"],
                average="macro",
            ),
        )
