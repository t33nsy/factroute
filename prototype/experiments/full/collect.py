import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from extract import dump, gold

sys.path.insert(0, str(Path("../..").resolve()))
from factcheck_research.prototype import Claim, Services, verify_claim


def key(t):
    return hashlib.sha256(" ".join(t.strip().rstrip(".").split()).encode()).hexdigest()


def file(t, mode):
    return Path(mode) / (key(t) + ".json")


def read(t, mode):
    return json.loads(file(t, mode).read_text("utf8"))


def run(mode):
    if mode not in ("graph", "web") or not os.getenv("WIKIDATA_USER_AGENT"):
        raise SystemExit("Set WIKIDATA_USER_AGENT and select graph or web.")
    Path(mode).mkdir(exist_ok=True)
    texts = [t for v in gold.values() for t, y in v]
    for phase in range(2):
        if phase:
            if not Path("chosen.json").exists():
                raise FileNotFoundError("Run match.py first")
            texts += sum(json.loads(Path("chosen.json").read_text("utf8")).values(), [])
        for attempt in range(3):
            missing = list(
                dict.fromkeys(t for t in texts if not file(t, mode).exists())
            )
            print(phase, attempt, len(missing), flush=True)
            if not missing:
                break
            for j, t in enumerate(missing):
                if file(t, mode).exists():
                    continue
                try:
                    s = Services(
                        backend="llama.cpp",
                        model="qwen3:4b-instruct",
                        local_url="http://127.0.0.1:11434/v1",
                        search_provider="wikipedia",
                    )
                    if mode == "web":
                        data = s.search(t)
                        time.sleep(0.35)
                    else:
                        data = asdict(
                            verify_claim(
                                s.extract, s.verifiers(), Claim(t), mode="graph-only"
                            )
                        )
                        if any(
                            e.get("kg", {}).get("technical_error")
                            for e in data["evidence"]
                        ):
                            raise ValueError(data["reason"])
                    dump(file(t, mode), data)
                    if j % 25 == 0:
                        print(j, flush=True)
                except Exception as e:
                    print("error", t[:40], str(e)[:160], flush=True)
                    time.sleep(3)
        remaining = {key(t) for t in texts if not file(t, mode).exists()}
        if remaining:
            raise SystemExit(f"{len(remaining)} missing {mode} responses. Run again to resume.")


if __name__ == "__main__":
    run(sys.argv[1])
