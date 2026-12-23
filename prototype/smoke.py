"""Local inference test with real weights and synthetic passages. No model server required."""

import argparse
from pathlib import Path

import numpy as np

from factcheck_research.claim_router.router import classifier
from factcheck_research.nli import NLI, decide
from factcheck_research.pipeline import Claim, Verifiers, verify_claim

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", type=Path)
    a = p.parse_args()
    model = NLI()
    assert decide(np.array([[0.9, 0.05, 0.05], [0.02, 0.96, 0.02]]))[0] == "NEI"
    assert model("No evidence", [])["label"] == "NEI"
    text = "Marie Curie was born in Warsaw."
    passages = [dict(title="Marie Curie", passage=text, url="https://example.org")]
    v = Verifiers(
        lambda _: dict(verdict="NEI"),
        lambda _: passages,
        model,
        map_claim=lambda _: {},
        classify=classifier(a.encoder),
    )
    claim = verify_claim(None, v, Claim(text), mode="routed")
    print(claim.evidence[0], claim.label, claim.reason)
    assert claim.label == "SUPPORTED"
