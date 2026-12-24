import re
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

OntologyType = Dict[str, Any]


def _alias_key(value: str) -> str:
    """Treat spaces, ID underscores and prose hyphens as word separators."""
    return re.sub(r"[\s_\-\u2010-\u2015]+", " ", value.strip().casefold())


@lru_cache(maxsize=32)
def _ontology_alias_entries(signature):
    """Return unique aliases mapped to concept IDs, longest aliases first."""
    aliases: Dict[str, tuple[str, str]] = {}
    for concept, kind, aliases_and_synonyms in signature:
        names = (concept, *aliases_and_synonyms)
        # A canonical service name should also be recognizable as natural
        # language, e.g. disaster_recovery_replication_service -> disaster
        # recovery replication. Do not guess abbreviations or substrings.
        if kind == "service" and concept.endswith("_service"):
            names = (*names, concept.removesuffix("_service").replace("_", " "))
        for name in names:
            if not isinstance(name, str):
                continue
            alias = name.strip()
            if alias:
                aliases.setdefault(_alias_key(alias), (alias, concept))
    return tuple(sorted(aliases.values(), key=lambda item: (-len(item[0]), item[0].casefold())))


@lru_cache(maxsize=32)
def _compile_ontology_alias_matcher(entries: tuple[tuple[str, str], ...]):
    """Compile a case-insensitive matcher, preferring longer aliases."""
    alias_to_concept = {_alias_key(alias): concept for alias, concept in entries}
    alternatives = []
    for alias, _concept in entries:
        left_boundary = r"(?<!\w)" if alias[0].isalnum() or alias[0] == "_" else ""
        right_boundary = r"(?!\w)" if alias[-1].isalnum() or alias[-1] == "_" else ""
        words = re.split(r"[\s_\-\u2010-\u2015]+", alias)
        expression = r"[\s_\-\u2010-\u2015]+".join(re.escape(word) for word in words)
        alternatives.append(left_boundary + expression + right_boundary)
    pattern = re.compile("|".join(alternatives), re.IGNORECASE) if alternatives else None
    return pattern, alias_to_concept


_batch_cache = ContextVar("ontology_batch_cache", default=None)


@contextmanager
def cache_fixed_ontology(ontology):
    """Reuse lookups during a batch with one unmodified ontology."""
    token = _batch_cache.set((ontology, _ontology_alias_matcher(ontology), {}))
    try:
        yield
    finally:
        _batch_cache.reset(token)


def _ontology_alias_matcher(ontology: OntologyType):
    """Cache by vocabulary content so edits to aliases invalidate the lookup."""
    batch = _batch_cache.get()
    if batch and batch[0] is ontology:
        return batch[1]
    signature = tuple(
        (concept, info.get("type"), tuple(
            name for field in ("aliases", "synonyms") for name in (info.get(field) or ())
            if isinstance(name, str)
        ))
        for concept, info in ontology.items()
    )
    return _compile_ontology_alias_matcher(_ontology_alias_entries(signature))


def _find_ontology_concepts(text: str, ontology: OntologyType) -> set[str]:
    """Find concepts whose canonical names or aliases occur as whole phrases."""
    pattern, alias_to_concept = _ontology_alias_matcher(ontology)
    if pattern is None:
        return set()
    batch = _batch_cache.get()
    cache = batch[2] if batch and batch[0] is ontology else None
    if cache is not None and text in cache:
        return set(cache[text])
    result = {alias_to_concept[_alias_key(m.group(0))] for m in pattern.finditer(text)}
    if cache is not None and len(cache) < 4096:
        cache[text] = frozenset(result)
    return result


def normalize_query_with_ontology(query: str, ontology: OntologyType) -> str:
    if not ontology:
        return query
    pattern, alias_to_concept = _ontology_alias_matcher(ontology)
    if pattern is None:
        return query
    return pattern.sub(
        lambda match: alias_to_concept[_alias_key(match.group(0))], query
    )


def extract_ontology_concepts(query: str, ontology: OntologyType) -> List[str]:
    found = _find_ontology_concepts(query, ontology)
    return [concept for concept in ontology if concept in found]


def resolve_ontology_concept(name: str, ontology: OntologyType) -> Optional[str]:
    if not name:
        return None
    _, lookup = _ontology_alias_matcher(ontology)
    return lookup.get(_alias_key(name))


def extract_ontology_mentions(text: str, ontology: OntologyType) -> List[str]:
    if not text or not ontology:
        return []
    found = _find_ontology_concepts(text, ontology)
    return [concept for concept in ontology if concept in found]


def group_concepts_by_type(concepts: Sequence[str], ontology: OntologyType) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {}
    for concept in concepts:
        concept_type = ontology.get(concept, {}).get("type", "unknown")
        grouped.setdefault(concept_type, [])
        if concept not in grouped[concept_type]:
            grouped[concept_type].append(concept)
    return grouped


def build_concept_description(concept: str, ontology: OntologyType) -> str:
    info = ontology.get(concept, {})
    aliases = ", ".join(info.get("aliases", []))
    synonyms = ", ".join(info.get("synonyms", []))
    description = info.get("description", "")
    parts = [part for part in [description, f"Aliases: {aliases}" if aliases else "", f"Synonyms: {synonyms}" if synonyms else ""] if part]
    return " ".join(parts).strip() or concept


def enrich_keywords_with_ontology(keywords: str, ontology: OntologyType) -> str:
    if not keywords:
        return ""
    keyword_list = [k.strip() for k in keywords.split(",") if k.strip()]
    enriched: List[str] = []
    for keyword in keyword_list:
        enriched.append(keyword)
        lower_keyword = keyword.lower()
        for concept, info in ontology.items():
            names = [concept] + info.get("aliases", []) + info.get("synonyms", [])
            if any(name and name.lower() == lower_keyword for name in names):
                enriched.append(concept)
                enriched.extend(info.get("aliases", []))
                enriched.extend(info.get("synonyms", []))
                break
    return ", ".join(sorted(set(enriched), key=enriched.index))


def boost_search_scores(results: list[dict], ontology: OntologyType) -> list[dict]:
    if not ontology:
        return results
    for item in results:
        score = item.get("distance", 0) if "distance" in item else 0
        text = " ".join(str(item.get(k, "")) for k in ["entity_name", "description", "keywords", "content"])
        boost = 0.1 * len(_find_ontology_concepts(text, ontology))
        item["distance"] = score - boost
    return sorted(results, key=lambda x: x.get("distance", 0))
