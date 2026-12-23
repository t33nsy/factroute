import random

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

torch.manual_seed(42)
torch.set_num_threads(4)
print(torch.cuda.get_device_name(), torch.__version__)


def sample(split, n):
    t = pq.read_table(
        "../" + split + ".parquet", columns=["premise", "hypothesis", "label"]
    )
    # This release stores the short claim in premise and the evidence in hypothesis.
    return [
        (x["hypothesis"], x["premise"], [1, 2, 0][x["label"]])
        for x in t.take(random.Random(42).sample(range(len(t)), n)).to_pylist()
    ]


pool = sample("dev", 7000)
dev = pool[:2000]
seen = {r[1] for r in dev}
test = [r for r in pool[2000:] if r[1] not in seen][:3000]
assert len(test) == 3000
held = {b for a, b, y in dev + test}
train = [r for r in sample("train", 35000) if r[1] not in held][:24000]
assert len(train) == 24000
rows = train + dev + test
y = np.array([r[2] for r in rows])
T, D, E = slice(0, 24000), slice(24000, 26000), slice(26000, 29000)
print([np.bincount(y[i]) for i in [T, D, E]])
metrics = []
history = []


def score(name, p):
    pred = p[E].argmax(1)
    metrics.append(
        [name, accuracy_score(y[E], pred), f1_score(y[E], pred, average="macro")]
    )
    print(metrics[-1])
    np.savez(name + ".npz", test=p[E], gold=y[E])
    np.savetxt(
        "fever.csv",
        metrics,
        delimiter=",",
        fmt="%s",
        header="model,accuracy,macro_f1",
        comments="",
    )


def batches(ix, size=64):
    for i in range(0, len(ix), size):
        yield ix[i : i + size]


def fit(name, m, forward, epochs, lr):
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    best = -1

    @torch.no_grad()
    def predict(ix):
        m.eval()
        return torch.cat(
            [forward(b).float().softmax(-1).cpu() for b in batches(ix)]
        ).numpy()

    from transformers import get_linear_schedule_with_warmup

    sched = get_linear_schedule_with_warmup(opt, 300, epochs * 750)
    for epoch in range(epochs):
        m.train()
        losses = []
        for b in batches(torch.randperm(len(train)).numpy(), 32):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(
                forward(b).float(), torch.tensor(y[b], device="cuda")
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
            sched.step()
            losses.append(loss.item())
        p = predict(np.arange(len(rows))[D])
        f = f1_score(y[D], p.argmax(1), average="macro")
        val = -np.log(p[np.arange(len(dev)), y[D]].clip(1e-10)).mean()
        history.append([name, epoch + 1, np.mean(losses), f, val])
        print(history[-1])
        np.savetxt(
            "history.csv",
            history,
            delimiter=",",
            fmt="%s",
            header="model,epoch,loss,dev_f1,val_loss",
            comments="",
        )
        if f > best:
            best = f
            at = epoch
            torch.save(m.state_dict(), name + ".pt")
        if epoch - at >= 3:
            break
    m.load_state_dict(torch.load(name + ".pt", weights_only=True))
    score(name, np.vstack([np.zeros((26000, 3)), predict(np.arange(26000, len(rows)))]))


def tuned():
    tok = AutoTokenizer.from_pretrained("../model")
    m = AutoModelForSequenceClassification.from_pretrained("../model").cuda()
    for block in [m.roberta.embeddings, *m.roberta.encoder.layer[:-2]]:
        block.requires_grad_(False)
    x = tok(
        [r[0] for r in rows],
        [r[1] for r in rows],
        truncation=True,
        max_length=192,
        padding=True,
        return_tensors="pt",
    )

    def forward(b):
        n = int(x.attention_mask[b].sum(1).max())
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=m.training):
            return m(**{k: v[b, :n].cuda() for k, v in x.items()}).logits

    fit("tuned", m, forward, 15, 2e-5)


tuned()
