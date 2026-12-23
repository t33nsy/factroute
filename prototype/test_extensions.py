import json
import unittest
from types import SimpleNamespace

from factcheck_research.atomic import extract
from factcheck_research.pipeline import Claim, Verifiers, verify_claim
from replay import rows, score


class Extensions(unittest.TestCase):
    def test_scoring(self):
        for r in rows("end.csv"):
            data = [
                x
                for x in rows("verdicts.csv")
                if x["mode"] == r["mode"]
                and x["source"] == r["source"]
                and x["gold"] != "unknown"
            ]
            self.assertEqual(len(data), 595)
            self.assertAlmostEqual(score(data), float(r["macro_f1"]))

    def test_two_stage(self):
        calls = []

        def request(service, url, body):
            calls.append(url)
            return {"response": json.dumps(["A is B."])}

        s = SimpleNamespace(
            local_url="http://localhost:11434/v1",
            model="test",
            counts={"llm_requests": 0},
            request=request,
            record_llm_usage=lambda *_: None,
        )
        self.assertEqual(extract(s, "two", "Q", "A"), ["A is B."])
        self.assertEqual(calls, ["http://localhost:11434/api/generate"] * 2)

    def test_hybrid(self):
        v = Verifiers(
            lambda _: dict(verdict="NEI"),
            lambda _: [],
            lambda *_: dict(label="NEI", evidence=[]),
            map_claim=lambda _: {},
        )
        self.assertEqual(verify_claim(None, v, Claim("Example")).label, "NEI")


if __name__ == "__main__":
    unittest.main()
