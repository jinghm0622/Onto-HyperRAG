"""Conservative English link-state cues for ontology retrieval."""

import re


_CLAUSE = re.compile(r"[.!?;\n]+")
_PRIMARY = re.compile(r"\b(?:primary|main|original|preferred)(?:\s+\w+){0,3}\s+(?:link|path|route|circuit|connection|uplink)\b")
_LINK = re.compile(r"\b(?:link|path|route|circuit|connection|uplink|trunk)\b")
_RECOVERY = re.compile(
    r"\b(?:recover(?:s|ed)?|restor(?:ed|es|ation)|return(?:s|ed)?\s+to\s+(?:normal|service)|"
    r"back\s+(?:up|online|in\s+service)|(?:available|usable|reachable|operational)\s+again|"
    r"regain(?:s|ed)?\s+(?:connectivity|reachability))\b"
)
_NEGATED_RECOVERY = re.compile(
    r"\b(?:not|never|no\s+longer|hasn't|isn't|doesn't)(?:\s+\w+){0,3}\s+"
    r"(?:recover(?:s|ed)?|restored|back|available|usable|reachable|operational|return(?:s|ed)?)\b"
)
_FAILURE = re.compile(r"\b(?:fail(?:s|ed|ure)?|outage|go(?:es)?\s+down|went\s+down|is\s+down|unreachable|los(?:es|t)\s+connectivity)\b")
_CONGESTION = re.compile(r"\b(?:congest(?:ed|ion)|(?:queue|buffer)s?\s+(?:build(?:s|ing)?\s+up|fill(?:s|ing)?|back(?:s|ing)?\s+up)|queueing\s+backlog)\b")
_CAPACITY = re.compile(r"\b(?:capacity|bandwidth|headroom|throughput|required\s+rate|available\s+rate)\b")
_SHORTFALL = re.compile(
    r"\b(?:shortfall|shortage|insufficient|inadequate|too\s+little|not\s+enough|"
    r"cannot\s+(?:carry|meet|support|satisfy|accommodate)|"
    r"can['’]t\s+(?:carry|meet|support|satisfy|accommodate)|"
    r"falls?\s+(?:short|below)|(?:demand|requirements?)\s+exceed(?:s)?|"
    r"less\s+than\s+(?:needed|required|requested|demanded))\b"
)


def infer_network_state_cues(query: str, ontology: dict) -> set[str]:
    """Use scope plus condition cues from one clause, with no corpus lookup.

    The output seeds evidence retrieval. It does not assert that a trigger
    condition is true in the live network.
    """
    active = set()
    for clause in _CLAUSE.split(query.casefold()):
        primary = bool(_PRIMARY.search(clause))
        if primary and _RECOVERY.search(clause) and not _NEGATED_RECOVERY.search(clause):
            active.add("service_recovered")
        elif primary and _FAILURE.search(clause):
            active.add("link_down")
        if _LINK.search(clause) and _CONGESTION.search(clause):
            active.add("congested")
        if _CAPACITY.search(clause) and _SHORTFALL.search(clause):
            active.add("capacity_shortfall")
    return {state for state in active if ontology.get(state, {}).get("type") == "state"}
