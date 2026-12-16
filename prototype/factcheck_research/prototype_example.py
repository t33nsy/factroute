"""Fixed API responses for the prototype's offline demonstration."""

import json
from urllib.parse import parse_qs, urlsplit

QUESTION = "What is known about Ada Lovelace and the Eiffel Tower?"
CLAIMS = [
    "Ada Lovelace was born in 1816.",
    "Ada Lovelace was a mathematician.",
    "The Eiffel Tower is in Paris.",
    "Ada Lovelace regularly attended public science lectures as a child.",
]
ANSWER = " ".join(CLAIMS)
MAPPINGS = (
    ("P569", "Ada Lovelace", "1816"),
    ("P106", "Ada Lovelace", "mathematician"),
    ("P131", "Eiffel Tower", "Paris"),
    ("NONE", "", ""),
)
LABELS = {
    "Ada Lovelace": "Q7259",
    "mathematician": "Q170790",
    "Eiffel Tower": "Q243",
    "Paris": "Q90",
}


def statement(qid: str, prop: str, value: dict) -> dict:
    return {
        "id": f"{qid}$demo-{prop}",
        "rank": "normal",
        "mainsnak": {"snaktype": "value", "datavalue": {"value": value}},
        "references": [{}],
    }


ENTITIES = {
    "Q7259": {
        "P31": [statement("Q7259", "P31", {"id": "Q5"})],
        "P569": [statement("Q7259", "P569", {
            "time": "+1815-12-10T00:00:00Z",
            "precision": 11,
            "calendarmodel": "http://www.wikidata.org/entity/Q1985727",
        })],
        "P106": [statement("Q7259", "P106", {"id": "Q170790"})],
    },
    "Q243": {"P131": [statement("Q243", "P131", {"id": "Q259463"})]},
    "Q259463": {"P131": [statement("Q259463", "P131", {"id": "Q90"})]},
}


def fixture_request(service: str, url: str, *, body=None, headers=None) -> dict:
    if service == "Tavily":
        return {"results": [{
            "url": "https://example.invalid/fixture",
            "title": "Sample passage",
            "content": "This sample contains no information that can be used to verify the claim.",
        }]}
    if service == "Wikidata":
        params = parse_qs(urlsplit(url).query)
        if params["action"] == ["wbsearchentities"]:
            label = params["search"][0]
            qid = LABELS.get(label)
            return {"search": [{"id": qid, "label": label}] if qid else []}
        qid = params["ids"][0]
        return {"entities": {qid: {"id": qid, "claims": ENTITIES.get(qid, {})}}}

    if service == "llama.cpp":
        name = body["response_format"]["json_schema"]["name"]
        data = body["messages"][-1]["content"]
    else:
        name = body["text"]["format"]["name"]
        data = body["input"]
    if name == "claims":
        value = {"claims": [{"text": claim, "span": claim} for claim in CLAIMS]}
    elif name == "graph_claim":
        prop, subject, obj = MAPPINGS[CLAIMS.index(json.loads(data))]
        value = {"property": prop, "subject": subject, "object": obj, "object_scope": "", "property_label": "", "kind": ""}
    elif name == "graph_repair":
        value = {"plans": []}
    else:
        value = {"label": "NEI", "reason": "The sample passage does not provide enough evidence for a verdict.", "citations": []}
    text = json.dumps(value, ensure_ascii=False)
    if service == "llama.cpp":
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    return {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}
