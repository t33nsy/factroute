import json
import re
from pathlib import Path

import numpy as np
import torch
from extract import answers, dump, gold, root
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

torch.set_num_threads(3)


def load(path, model):
    return AutoTokenizer.from_pretrained(path), model.from_pretrained(
        path
    ).cuda().half().eval()


tok, enc = load("../mini", AutoModel)
nt, nli = load("../model", AutoModelForSequenceClassification)


@torch.no_grad()
def embed(text):
    x = tok(
        text, padding=True, truncation=True, max_length=192, return_tensors="pt"
    ).to("cuda")
    return (
        torch.nn.functional.normalize(
            (enc(**x).last_hidden_state.float() * x.attention_mask.unsqueeze(2)).sum(1)
        )
        .cpu()
        .numpy()
    )


@torch.no_grad()
def entail(pairs):
    out = []
    for j in range(0, len(pairs), 48):
        a, b = zip(*pairs[j : j + 48])
        x = nt(
            list(a),
            list(b),
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to("cuda")
        out.extend(nli(**x).logits.float().softmax(1)[:, 1].tolist())
    return out


def norm(t):
    return " ".join(t.lower().strip(" .").split())


def nums(t):
    return set(re.findall(r"\b\d+(?:[.,]\d+)?\b", t))


Path("align").mkdir(exist_ok=True)
for i, a in answers.items():
    f = Path("align") / f"{i}.json"
    if f.exists():
        continue
    if not (root / f"{i}-two.json").exists():
        raise FileNotFoundError("Run extract.py first")
    texts = {
        k: json.loads((root / f"{i}-{k}.json").read_text("utf8"))["texts"]
        for k in ["zero", "few", "two"]
    }
    texts["sentence"] = [s["text"] for s in a["sentences"].values()]
    candidates = list(dict.fromkeys(sum(texts.values(), [])))
    refs = [r for r, y in gold[i]]
    mat = embed(candidates) @ embed(refs).T
    pairs = []
    score = np.zeros_like(mat)
    for j, c in enumerate(candidates):
        for k, r in enumerate(refs):
            if norm(c) == norm(r):
                score[j, k] = 1
            elif mat[j, k] >= 0.55 and nums(c) == nums(r):
                pairs.append((j, k))
    prob = entail(
        [(candidates[j], refs[k]) for j, k in pairs]
        + [(refs[k], candidates[j]) for j, k in pairs]
    )
    for h, (j, k) in enumerate(pairs):
        score[j, k] = min(prob[h], prob[h + len(pairs)])
    support = entail([(a["response"], c) for c in candidates])
    texts["filter"] = []
    for c in texts["zero"]:
        if support[candidates.index(c)] >= 0.5 and norm(c) not in map(
            norm, texts["filter"]
        ):
            texts["filter"].append(c)
    dump(
        f,
        dict(texts=texts, candidates=candidates, score=score.tolist(), support=support),
    )
    print(i)
