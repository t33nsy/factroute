"""Qwen-only baseline for individual claims, with no external retrieval."""
import argparse
import json
from urllib.request import urlopen


def classify(text):
    body = {
        "model": "qwen3:4b-instruct",
        "stream": False,
        "options": {"temperature": 0, "num_predict": 12},
        "format": {"type": "string", "enum": ["SUPPORTED", "REFUTED", "NEI"]},
        "prompt": "Classify this factual claim using internal knowledge only. "
        "Answer SUPPORTED if true, REFUTED if false, NEI if uncertain. Claim: " + text,
    }
    with urlopen("http://127.0.0.1:11434/api/generate", json.dumps(body).encode(), timeout=150) as r:
        return json.loads(json.load(r)["response"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", action="append", required=True)
    args = parser.parse_args()
    print(json.dumps([{"text": text, "label": classify(text)} for text in args.claim], indent=2))
