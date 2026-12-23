"""Network-free regression tests. Run python -m unittest -v test_hybrid."""
import unittest
from unittest.mock import Mock

from factcheck_research.pipeline import Claim, verify_claim
from factcheck_research.prototype import ServiceError, Services
from factcheck_research.web_search import missing_quantities


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.http = Mock(return_value={"query": {"pages": [
            {"pageid": 11, "title": "Tower", "index": 1, "extract": "The tower is 330 metres tall."}
        ]}})
        self.s = Services(backend="llama.cpp", model="test", local_url="http://localhost",
                          request=self.http, search_provider="wikipedia")
        self.s.map_claim = Mock(return_value={"property": None})
        self.s.complete = Mock(return_value={"label": "SUPPORTED", "reason": "Direct statement.",
                                            "citations": [{"id": 1, "quote": "330 metres tall"}]})

    def check_claim(self, text="The tower is 330 metres tall.", mode="hybrid", repair=False):
        return verify_claim(self.s.extract, self.s.verifiers(graph_repair=repair), Claim(text), mode=mode)

    def test_graph_decisive(self):
        self.s.map_claim.return_value = {"property": "P569"}
        for label in ("SUPPORTED", "REFUTED"):
            self.s.kg.verify = Mock(return_value={"verdict": label, "evidence": []})
            self.assertEqual(self.check_claim("A was born in 1900.").label, label)
        self.http.assert_not_called()

    def test_web_only(self):
        c = self.check_claim(mode="web-only")
        self.s.map_claim.assert_not_called()
        self.assertEqual(c.evidence[0]["web"][0]["url"], "https://en.wikipedia.org/?curid=11")
        self.assertEqual(self.s.counts["web_search_requests"], 1)

    def test_routing(self):
        for route in ("text", "compound", "rule"):
            v = self.s.verifiers()
            v.classify = Mock(return_value=route)
            c = verify_claim(self.s.extract, v, Claim("The tower is 330 metres tall."), mode="routed")
            self.assertEqual(c.evidence[0]["predicted_type"], route)
            self.assertEqual(c.label, "SUPPORTED")
            self.assertEqual(self.s.map_claim.call_count, int(route == "rule"))
        self.assertEqual(self.s.counts["web_search_requests"], 3)

    def test_routed_rule_decisive(self):
        self.s.map_claim.return_value = {"property": "P569"}
        self.s.kg.verify = Mock(return_value={"verdict": "REFUTED", "evidence": []})
        v = self.s.verifiers()
        v.classify = lambda _: "rule"
        c = verify_claim(self.s.extract, v, Claim("Born in 1900."), mode="routed")
        self.assertEqual(c.label, "REFUTED")
        self.http.assert_not_called()

    def test_routed_requires_prediction(self):
        with self.assertRaises(ValueError):
            self.check_claim(mode="routed")

    def test_missing_mapping(self):
        self.assertEqual(self.check_claim().label, "SUPPORTED")
        self.assertEqual(len(self.s.search_log), 1)

    def test_graph_only(self):
        self.assertEqual(self.check_claim(mode="graph-only").label, "NEI")
        self.http.assert_not_called()

    def test_release_order(self):
        self.s.map_claim.return_value = {"property": "P175"}
        self.http.return_value = {"batchcomplete": True}
        c = self.check_claim("X is Y's first full-length studio album.", repair=True)
        self.assertEqual((c.source, c.label), ("kg+web", "NEI"))
        self.s.complete.assert_not_called()
        self.http.assert_called_once()

    def test_bad_quote(self):
        for citation in ({"id": 1, "quote": "invented"}, {"id": 3, "quote": "330 metres tall"},
                         {"id": True, "quote": "330 metres tall"}):
            self.s.complete.return_value["citations"] = [citation]
            self.assertEqual(self.check_claim().label, "NEI")

    def test_missing_quantity(self):
        self.assertEqual(self.check_claim("The tower is 500 metres tall.").label, "NEI")
        self.assertEqual(missing_quantities("Two terms from 2009 to 2017", ["2009 to 2017"]), ["2"])
        self.assertFalse(missing_quantities("Two terms", ["2 terms"]))

    def test_refutation(self):
        self.s.complete.return_value["label"] = "REFUTED"
        self.assertEqual(self.check_claim("The tower is 500 metres tall.").label, "REFUTED")

    def test_unexpected_api_result(self):
        self.http.return_value = {"query": {}}
        with self.assertRaises(ServiceError):
            self.check_claim()

    def test_tavily(self):
        self.s.search_provider = "tavily"
        self.http.return_value = {"results": [
            {"title": "Tower", "url": "https://example.org/", "content": "330 metres tall"}]}
        self.assertEqual(self.check_claim().label, "SUPPORTED")
        self.assertEqual(self.http.call_args.args[0], "Tavily")


if __name__ == "__main__":
    unittest.main()
