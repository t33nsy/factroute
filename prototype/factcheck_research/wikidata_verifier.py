"""Conservative Wikidata rules for the runnable prototype."""

from __future__ import annotations

import re
import unicodedata
from calendar import monthrange
from collections import deque
from datetime import date
from typing import Callable

DATE_PROPERTIES = {"P569", "P577"}
PROPERTIES = ("P569", "P106", "P131", "P175", "P577")
GREGORIAN = "Q1985727"
HUMAN = "Q5"
DATE_CLAIM = re.compile(r"([0-9]{4})(?:-([0-9]{2})(?:-([0-9]{2}))?)?")
WIKIDATA_TIME = re.compile(r"\+([0-9]+)-([0-9]{2})-([0-9]{2})T00:00:00Z")
ITEM_ID = re.compile(r"Q[1-9][0-9]*")
Interval = tuple[date, date]
Query = Callable[[dict[str, str]], dict]


def date_interval(year: int, month: int | None, day: int | None) -> Interval | None:
    try:
        if day is not None and month is not None:
            point = date(year, month, day)
            return point, point
        if month is not None:
            return date(year, month, 1), date(year, month, monthrange(year, month)[1])
        return date(year, 1, 1), date(year, 12, 31)
    except ValueError:
        return None


def claim_interval(text: str) -> Interval | None:
    match = DATE_CLAIM.fullmatch(text)
    if match is None:
        return None
    year, month, day = match.groups()
    return date_interval(int(year), int(month) if month else None, int(day) if day else None)


def wikidata_interval(value: dict) -> Interval | None:
    calendar = value.get("calendarmodel", "").rsplit("/", 1)[-1]
    match = WIKIDATA_TIME.fullmatch(value.get("time", ""))
    precision = value.get("precision")
    if not match or calendar != GREGORIAN or precision not in (9, 10, 11):
        return None
    if any(value.get(field, 0) != 0 for field in ("timezone", "before", "after")):
        return None
    year, month, day = map(int, match.groups())
    return date_interval(year, month if precision >= 10 else None, day if precision == 11 else None)


def normalized_label(label: str) -> str:
    text = unicodedata.normalize("NFKC", label).casefold()
    text = re.sub(r"[‐‑‒–—−-]", " ", text).replace("’", "'")
    return " ".join(text.split())


def statement_evidence(entity: dict, prop: str, statement: dict) -> dict:
    entity_id = entity["id"]
    statement_id = statement.get("id")
    fragment = statement_id or prop
    return {
        "entity_id": entity_id,
        "revision": entity.get("lastrevid"),
        "statement_id": statement_id,
        "property": prop,
        "rank": statement.get("rank"),
        "value": statement["mainsnak"]["datavalue"]["value"],
        "url": f"https://www.wikidata.org/wiki/{entity_id}#{fragment}",
    }


def result(verdict: str, reason: str, evidence: list[dict] | None = None) -> dict:
    return {"verdict": verdict, "reason": reason, "evidence": evidence or []}


class WikidataVerifier:
    def __init__(self, query: Query, choose=None):
        self.query = query
        self.choose = choose
        self.entities: dict[str, dict] = {}
        self.links: dict[tuple[str, str, bool, str | None], dict] = {}

    def link(self, label: str, *, require_human: bool = False, within: str | None = None, context: str = "", role: str = "") -> str | None:
        return self.link_details(label, require_human=require_human, within=within,
                                 context=context, role=role)["selected_qid"]

    def link_details(self, label: str, *, require_human: bool = False, within: str | None = None,
                     context: str = "", role: str = "") -> dict:
        details = self._find_candidates(label, require_human=require_human, within=within)
        shortlist = [candidate for candidate in details["candidates"] if candidate["eligible"]][:6]
        if details["selected_qid"] or not self.choose or not shortlist:
            return details
        selected = self.choose("entity", label, context, role, shortlist)
        return {**details, "selected_qid": selected,
                "status": "linked_contextually" if selected else "contextual_abstention",
                "search_status": details["status"]}

    def _find_candidates(self, label: str, *, require_human: bool, within: str | None) -> dict:
        # Detect Russian input by matching its Cyrillic alphabet.
        language = "ru" if re.search(r"[\u0410-\u044f\u0401\u0451]", label) else "en"
        expected = normalized_label(label)
        if not expected:
            return {"query": label, "language": language, "selected_qid": None,
                    "status": "empty_label", "candidates": []}
        key = (language, expected, require_human, within)
        if key in self.links:
            return self.links[key]
        response = self.query(
            {
                "action": "wbsearchentities", "search": label, "language": language,
                "uselang": language, "type": "item", "limit": "10",
            }
        )
        matches = set()
        candidates = []
        for entry in response.get("search", []):
            qid = entry.get("id", "")
            labels = (entry.get("label"), entry.get("match", {}).get("text"))
            if not isinstance(qid, str) or not ITEM_ID.fullmatch(qid):
                continue
            exact = any(isinstance(name, str) and normalized_label(name) == expected for name in labels)
            if exact:
                matches.add(qid)
            candidates.append({
                "qid": qid, "label": labels[0], "matched_text": labels[1],
                "description": entry.get("description"), "exact_match": exact,
            })
        eligible = matches or ({candidate["qid"] for candidate in candidates[:6]} if self.choose else set())
        if require_human:
            eligible = {
                qid for qid in eligible
                if any(value == HUMAN for value, _ in self.item_values(qid, "P31"))
            }
        if within:
            eligible = {
                qid for qid in eligible
                if self.verify_location(qid, within)["verdict"] == "SUPPORTED"
            }
        for candidate in candidates:
            candidate["eligible"] = candidate["qid"] in eligible
        selected = next(iter(eligible)) if matches and len(eligible) == 1 else None
        if selected:
            status = "linked"
        elif not candidates:
            status = "no_candidates"
        elif not matches:
            status = "no_exact_match"
        elif not eligible:
            status = "filtered_out"
        else:
            status = "ambiguous"
        details = {
            "query": label, "language": language, "require_human": require_human,
            "within_qid": within, "selected_qid": selected, "status": status,
            "candidates": candidates,
        }
        self.links[key] = details
        return details

    def entity(self, qid: str) -> dict:
        if qid not in self.entities:
            response = self.query({"action": "wbgetentities", "ids": qid, "props": "claims|info"})
            self.entities[qid] = response.get("entities", {}).get(qid, {})
        return self.entities[qid]

    def statements(self, qid: str, prop: str) -> list[dict]:
        claims = self.entity(qid).get("claims", {})
        return [s for s in claims.get(prop, []) if s.get("rank") != "deprecated"]

    def verify(self, claim: dict, *, context: str = "") -> dict:
        linking = {}
        verdict = self._verify(claim, linking, context)
        verdict["linking"] = linking
        return verdict

    def _verify(self, claim: dict, linking: dict, context: str) -> dict:
        def link_entity(role, label, **constraints):
            details = self.link_details(label, context=context, role=role, **constraints)
            linking[role] = {**details, "query": label}
            return details["selected_qid"]

        prop = claim["property"]
        subject, obj = claim.get("subject"), claim.get("object")
        if prop not in PROPERTIES or not subject or not obj:
            return result("NEI", "The claim falls outside the Wikidata rule set.")
        subject_id = link_entity("subject", subject, require_human=prop in {"P569", "P106"})
        if subject_id is None:
            return result("NEI", "The Wikidata entity could not be identified unambiguously.")
        if prop == "P569":
            return self.verify_birth_date(subject_id, obj)
        if prop == "P577":
            return self.verify_release_date(subject_id, obj)
        scope = claim.get("object_scope", "")
        scope_id = link_entity("object_scope", scope) if prop == "P131" and scope else None
        if scope and scope_id is None:
            return result("NEI", "The containing region could not be identified unambiguously.")
        object_id = link_entity("object", obj, within=scope_id)
        if object_id is None:
            return result("NEI", "The Wikidata property value could not be identified unambiguously.")
        if prop == "P131":
            location = self.verify_location(subject_id, object_id)
            if scope_id and location["verdict"] == "SUPPORTED":
                location["evidence"].extend(self.verify_location(object_id, scope_id)["evidence"])
            return location
        for value, evidence in self.item_values(subject_id, prop):
            if value == object_id:
                return result("SUPPORTED", "Wikidata lists the matching property value.", [evidence])
        return result("NEI", "No applicable statement contains the expected property value.")

    def verify_release_date(self, qid: str, text: str) -> dict:
        stated = claim_interval(text)
        if stated is None:
            return result("NEI", "Could not determine the date interval from the claim.")
        lower, upper = stated
        for statement in self.statements(qid, "P577"):
            value = statement.get("mainsnak", {}).get("datavalue", {}).get("value")
            interval = wikidata_interval(value) if isinstance(value, dict) else None
            if interval and not statement.get("qualifiers") and lower <= interval[0] <= interval[1] <= upper:
                evidence = statement_evidence(self.entity(qid), "P577", statement)
                return result("SUPPORTED", "Wikidata lists a release date within the claimed interval.", [evidence])
        return result("NEI", "No supporting release date without qualifiers was found.")

    def verify_birth_date(self, qid: str, text: str) -> dict:
        stated = claim_interval(text)
        if stated is None:
            return result("NEI", "Could not determine the date interval from the claim.")

        dates = []
        evidence = []
        has_reference = False
        for statement in self.statements(qid, "P569"):
            snak = statement.get("mainsnak", {})
            value = snak.get("datavalue", {}).get("value")
            interval = wikidata_interval(value) if isinstance(value, dict) else None
            if interval is None or statement.get("qualifiers"):
                return result("NEI", "The graph contains a date whose precision, calendar, or qualifiers are unsupported.")
            dates.append(interval)
            evidence.append(statement_evidence(self.entity(qid), "P569", statement))
            has_reference = has_reference or bool(statement.get("references"))

        if not dates:
            return result("NEI", "Wikidata has no date of birth for this entity.")
        if max(start for start, _ in dates) > min(end for _, end in dates):
            return result("NEI", "Active Wikidata statements about the date of birth disagree.", evidence)
        lower, upper = stated
        if all(lower <= start <= end <= upper for start, end in dates):
            return result("SUPPORTED", "The Wikidata date of birth falls within the claimed interval.", evidence)
        if has_reference and all(end < lower or start > upper for start, end in dates):
            return result("REFUTED", "The Wikidata date of birth does not overlap the claimed interval.", evidence)
        return result("NEI", "The statement lacks sufficient precision or references for a verdict.", evidence)

    def item_values(self, qid: str, prop: str):
        for statement in self.statements(qid, prop):
            if statement.get("qualifiers"):
                continue
            value = statement.get("mainsnak", {}).get("datavalue", {}).get("value")
            item_id = value.get("id", "") if isinstance(value, dict) else ""
            if ITEM_ID.fullmatch(item_id):
                yield item_id, statement_evidence(self.entity(qid), prop, statement)

    def verify_location(self, start: str, target: str) -> dict:
        queue = deque([(start, [])])
        visited = {start}
        expanded = 0
        while queue and expanded < 16:
            current, path = queue.popleft()
            expanded += 1
            for parent, evidence in self.item_values(current, "P131"):
                if parent in visited:
                    continue
                next_path = [*path, evidence]
                if parent == target:
                    return result("SUPPORTED", "A chain of administrative locations was found.", next_path)
                if len(next_path) < 4:
                    queue.append((parent, next_path))
                    visited.add(parent)
        return result("NEI", "No supporting chain of administrative locations was found.")
