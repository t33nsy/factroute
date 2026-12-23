import csv
import json
from functools import lru_cache
from pathlib import Path

import torch
from collect import Claim, file, gold, read, verify_claim
from match import answers, matches
from sklearn.metrics import f1_score

from factcheck_research.nli import LABELS, NLI
from factcheck_research.pipeline import Verifiers


def save(f, data):
    with open(f, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)


winner = Path("winner.txt").read_text()
chosen = json.loads(Path("chosen.json").read_text("utf8"))
texts = list(
    dict.fromkeys([t for v in gold.values() for t, y in v] + sum(chosen.values(), []))
)
for mode in ["graph", "web"]:
    missing = [t for t in texts if not file(t, mode).exists()]
    print(mode, len(missing))
    assert not missing
net = NLI(not Path("tuned.pt").exists())
if Path("tuned.pt").exists():
    net.net.load_state_dict(
        torch.load("tuned.pt", map_location="cpu", weights_only=True)
    )


@lru_cache(None)
def check(t):
    g = read(t, "graph")
    w = read(t, "web")
    if not w:
        return g["label"], "NEI", 0
    return g["label"], net(t, w)["label"], len(w)


summary = []
details = []
extra = []
for source in ["oracle", winner]:
    for mode in ["graph-only", "web-only", "hybrid"]:
        start = len(details)
        u = queries = attempts = 0
        for i in answers:
            if source == "oracle":
                claims = [t for t, y in gold[i]]
                pairs = {k: k for k in range(len(claims))}
            else:
                claims, pairs, _ = matches(i, winner)
            reverse = {k: j for j, k in pairs.items()}
            labels = []
            for j, t in enumerate(claims):
                g, w, n = check(t)

                def search(_):
                    return read(t, "web")

                v = Verifiers(
                    lambda _: dict(verdict=g),
                    search,
                    lambda *_: dict(label=w, evidence=[]),
                    map_claim=lambda _: dict(property="snapshot"),
                )
                label = verify_claim(None, v, Claim(t), mode=mode).label
                labels.append(label)
                queries += int(mode == "web-only" or (mode == "hybrid" and g == "NEI"))
                attempts += mode != "web-only"
                if j not in pairs:
                    u += label != "NEI"
                    extra.append(dict(answer=i, mode=mode, text=t, label=label))
            for k, (ref, y) in enumerate(gold[i]):
                j = reverse.get(k)
                details.append(
                    dict(
                        source=source,
                        mode=mode,
                        answer=i,
                        idx=k,
                        reference=ref,
                        claim=claims[j] if j != None else "",
                        matched=int(j != None),
                        gold="unknown" if y == "unknown" else LABELS[int(y)],
                        label=labels[j] if j != None else "NEI",
                    )
                )
        a = [r for r in details[start:] if r["gold"] != "unknown"]
        assert len(a) == 595
        true = [r["gold"] for r in a]
        pred = [r["label"] for r in a]
        ok = sum(x == y for x, y in zip(true, pred))
        nei = pred.count("NEI")
        miss = sum(not r["matched"] for r in a)
        summary.append(
            dict(
                source=source,
                mode=mode,
                correct=ok,
                wrong=595 - nei - ok,
                missed=miss,
                abstain=nei - miss,
                macro_f1=f1_score(true, pred, labels=LABELS[:2], average="macro"),
                unmatched_decisions=u,
                strict_f1=2 * ok / (595 + 595 - nei + u),
                graph=attempts,
                search=queries,
            )
        )
save("end.csv", summary)
save("details.csv", details)
save("extra.csv", extra)
save(
    "predictions.csv",
    [
        dict(text=t, graph=check(t)[0], web=check(t)[1], passages=check(t)[2])
        for t in texts
    ],
)
print(summary)
