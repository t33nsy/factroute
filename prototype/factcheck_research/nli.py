"""Plug into FactRoute with v = attach(services.verifiers())."""

from pathlib import Path

ROOT = Path(__file__).parent
LABELS = ("REFUTED", "SUPPORTED", "NEI")


def decide(p):
    # Require consensus among confident non-neutral passages.
    hits = [
        (i, int(row.argmax()))
        for i, row in enumerate(p)
        if row.max() >= 0.8 and row.argmax() != 2
    ]
    if len(set(j for _, j in hits)) != 1:
        return "NEI", []
    return LABELS[hits[0][1]], [i for i, _ in hits]


class NLI:
    def __init__(self, tuned=True, folder=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        folder = folder or ROOT.parent / "experiments" / "model"
        if not Path(folder).is_dir():
            raise FileNotFoundError("Run python experiments/assets.py model first")
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.net = AutoModelForSequenceClassification.from_pretrained(folder)
        if [self.net.config.id2label[i].lower() for i in range(3)] != [
            "contradiction",
            "entailment",
            "neutral",
        ]:
            raise ValueError("Unexpected NLI label order")
        if tuned:
            from safetensors.torch import load_file

            state = self.net.state_dict()
            for name in ("block4", "block5", "head"):
                state.update(load_file(ROOT / "weights" / (name + ".safetensors")))
            self.net.load_state_dict(state)
        self.net.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def __call__(self, claim, passages):
        import torch

        if not passages:
            return dict(label="NEI", evidence=[], reason="No passages")
        x = self.tok(
            [p["title"] + ". " + p["passage"] for p in passages],
            [claim] * len(passages),
            truncation=True,
            max_length=192,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            p = self.net(**x.to(self.net.device)).logits.softmax(1).cpu().numpy()
        label, ix = decide(p)
        return dict(
            label=label,
            evidence=[passages[i] for i in ix],
            reason="NLI probabilities R/S/N: " + str(p.round(3).tolist()),
        )


def attach(verifiers, tuned=True):
    verifiers.nli = NLI(tuned)
    return verifiers
