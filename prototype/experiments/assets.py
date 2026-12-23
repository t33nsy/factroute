"""Download public assets into ignored directories and verify the exact bytes."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def url(key):
    folder, _, name = key.partition("/")
    if folder in ("model", "mini"):
        model = {
            "model": "cross-encoder/nli-MiniLM2-L6-H768",
            "mini": "sentence-transformers/all-MiniLM-L6-v2",
        }[folder]
        return f"https://huggingface.co/{model}/resolve/main/{name}"
    if key == "answers.jsonl":
        return "https://raw.githubusercontent.com/yuxiaw/Factcheck-GPT/a9e6a04a953ad880806529c504a679dd1ad06528/factcheck-GPT-benchmark.jsonl"
    return (
        "https://huggingface.co/datasets/pietrolesci/nli_fever/resolve/main/data/"
        + Path(key).stem
        + "-00000-of-00001.parquet"
    )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["model", "all"])
    args = parser.parse_args()
    for key, sha in json.loads((ROOT / "assets.json").read_text()).items():
        if args.group == "model" and not key.startswith("model/"):
            continue
        target = ROOT / key
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            temp = target.with_suffix(".part")
            with (
                urllib.request.urlopen(url(key), timeout=180) as r,
                temp.open("wb") as f,
            ):
                shutil.copyfileobj(r, f)
            if digest(temp) != sha:
                raise ValueError(f"Unexpected download: {key}")
            temp.replace(target)
        if digest(target) != sha:
            raise ValueError(f"Unexpected local file: {target}")
        print("OK", key)
