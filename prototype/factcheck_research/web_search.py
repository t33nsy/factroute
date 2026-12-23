"""English Wikipedia search and lead retrieval in one MediaWiki request."""

import re
from urllib.parse import urlencode


def missing_quantities(claim: str, quotes: list[str]) -> list[str]:
    """Conservative support check for explicit English counts and numbers."""
    numbers = "zero one two three four five six seven eight nine ten eleven twelve".split()
    aliases = {word: str(i) for i, word in enumerate(numbers)}

    def values(text):
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.casefold())
        tokens = re.findall(r"\b(?:\d+(?:\.\d+)?|" + "|".join(numbers) + r")\b", text)
        return {aliases.get(t, t) for t in tokens}

    return sorted(values(claim) - values(" ".join(quotes)))


def keywords(claim: str) -> str:
    # Avoid requiring a possibly false date or number in the retrieved article.
    stop = set("a an and are as at by for from had has have in is it of on or that the to was were with".split())
    words = re.findall(r"[^\W\d_]+", claim)
    terms = [w for w in words if w.lower() not in stop and len(w) > 1]
    return " ".join(dict.fromkeys(terms or words))[:240] or claim[:240]


def wikipedia_url(query: str) -> str:
    return "https://en.wikipedia.org/w/api.php?" + urlencode({
        "action": "query", "format": "json", "formatversion": 2,
        "generator": "search", "gsrsearch": query, "gsrnamespace": 0, "gsrlimit": 4,
        "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 4,
    })


def wikipedia_passages(response: dict) -> list[dict]:
    # MediaWiki omits 'query' when a generator finds no pages.
    if "query" not in response and "batchcomplete" in response:
        return []
    query = response.get("query")
    if not isinstance(query, dict) or not isinstance(query.get("pages"), list):
        raise ValueError("Unexpected Wikipedia response")
    pages = []
    for item in query["pages"]:
        if not isinstance(item, dict) or type(item.get("pageid")) is not int:
            raise ValueError("Invalid Wikipedia page")
        lead = item.get("extract")
        if isinstance(lead, str) and lead.strip():
            pages.append((item.get("index", 999), item["pageid"], item.get("title", ""), lead))
    return [
        {"id": rank, "url": f"https://en.wikipedia.org/?curid={pid}",
         "title": title, "passage": " ".join(lead.split())[:1400]}
        for rank, (_, pid, title, lead) in enumerate(sorted(pages)[:4], 1)
    ]
