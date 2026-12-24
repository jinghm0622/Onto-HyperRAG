# Adapted from iMoonLab/Hyper-RAG (Apache-2.0). Modified for Onto-HyperRAG by huimin jing.
import asyncio
from copy import deepcopy
import json
import re
from typing import Union
from collections import Counter, defaultdict
from itertools import combinations
import warnings


from .utils import (
    logger,
    clean_str,
    compute_mdhash_id,
    decode_tokens_by_tiktoken,
    encode_string_by_tiktoken,
    is_float_regex,
    list_of_list_to_csv,
    pack_user_ass_to_openai_messages,
    split_string_by_multi_markers,
    truncate_list_by_token_size,
    deduplicate_by_key,
)
from .base import (
    BaseKVStorage,
    BaseVectorStorage,
    TextChunkSchema,
    QueryParam, BaseHypergraphStorage,
)

from .prompt import GRAPH_FIELD_SEP, PROMPTS
from .ontology import (
    extract_ontology_concepts,
    extract_ontology_mentions,
    resolve_ontology_concept,
    group_concepts_by_type,
    build_concept_description,
    enrich_keywords_with_ontology,
)
from .ontology_schema import validate_hyperedge
from .policy_retrieval import explicit_services, filter_joint_sources, text_relevance
from .state_cues import infer_network_state_cues

def chunking_by_token_size(
    content: str, overlap_token_size=128, max_token_size=1024, tiktoken_model="gpt-4o"
):
    tokens = encode_string_by_tiktoken(content, model_name=tiktoken_model)
    results = []
    for index, start in enumerate(
        range(0, len(tokens), max_token_size - overlap_token_size)
    ):
        chunk_content = decode_tokens_by_tiktoken(
            tokens[start : start + max_token_size], model_name=tiktoken_model
        )
        results.append(
            {
                "tokens": min(max_token_size, len(tokens) - start),
                "content": chunk_content.strip(),
                "chunk_order_index": index,
            }
        )
    return results


def _serialize_entity_set(entity_set):
    if isinstance(entity_set, tuple):
        return list(entity_set)
    return entity_set


def _serialize_text_unit(text_unit: dict, item_id: int) -> dict:
    source_context_id = text_unit.get("source_context_id") or text_unit.get("id")
    serialized = {
        "id": item_id,
        "chunk_id": source_context_id or text_unit.get("chunk_id"),
        "storage_chunk_id": text_unit.get("chunk_id"),
        "source_context_id": source_context_id,
        "content": text_unit.get("content", ""),
        "full_doc_id": text_unit.get("full_doc_id"),
        "chunk_order_index": text_unit.get("chunk_order_index"),
    }
    for key in [
        "category",
        "source_type",
        "source_group_id",
        "source_document",
        "source_section",
        "source_url",
        "annotation_status",
        "concepts",
        "ontology_concepts",
        "constraints",
        "conditions",
        "source",
        "destination",
        "policy_scope",
        "hyperedges",
        "ontology_hyperedges",
    ]:
        value = text_unit.get(key)
        if value is None:
            continue
        if key in {"hyperedges", "ontology_hyperedges"}:
            serialized[key] = [
                _serialize_entity_set(item) if isinstance(item, (list, tuple)) else item
                for item in value
            ]
        else:
            serialized[key] = value
    return serialized


def _with_retrieval_channel(items: list[dict], channel: str) -> list[dict]:
    tagged = []
    for item in items or []:
        copied = dict(item)
        channels = list(copied.get("retrieval_channels", []) or [])
        if channel not in channels:
            channels.append(channel)
        copied["retrieval_channels"] = channels
        tagged.append(copied)
    return tagged


def _merge_retrieval_items(items: list[dict], key: str) -> list[dict]:
    """Deduplicate retrieval items while retaining all contributing channels."""
    merged = {}
    order = []
    for item in items or []:
        raw_key = item.get(key)
        item_key = tuple(raw_key) if isinstance(raw_key, list) else raw_key
        if item_key not in merged:
            merged[item_key] = dict(item)
            merged[item_key]["retrieval_channels"] = list(
                item.get("retrieval_channels", []) or []
            )
            order.append(item_key)
            continue
        channels = merged[item_key].setdefault("retrieval_channels", [])
        for channel in item.get("retrieval_channels", []) or []:
            if channel not in channels:
                channels.append(channel)
    return [merged[item_key] for item_key in order]


def _unique_preserve_order(values):
    unique_values = []
    for value in values:
        if value is None:
            continue
        if value not in unique_values:
            unique_values.append(value)
    return unique_values


def _normalize_concept_list(raw_concepts, ontology: dict) -> list[str]:
    concepts = []
    for concept in raw_concepts or []:
        canonical = resolve_ontology_concept(str(concept), ontology) or str(concept)
        if canonical not in concepts:
            concepts.append(canonical)
    return concepts


def _edge_members_and_assertions(raw_edge, ontology: dict):
    """Canonicalize an annotated hyperedge record without dropping its schema labels."""
    if isinstance(raw_edge, dict):
        raw_members = (
            raw_edge.get("members")
            or raw_edge.get("entity_set")
            or raw_edge.get("id_set")
            or []
        )
        assertions = list(raw_edge.get("relation_assertions") or [])
        if raw_edge.get("relation"):
            assertions.append(
                {
                    "relation": raw_edge.get("relation"),
                    "source": raw_edge.get("source"),
                    "target": raw_edge.get("target"),
                }
            )
    else:
        raw_members = raw_edge or []
        assertions = []

    members = _normalize_concept_list(raw_members, ontology)
    canonical_assertions = []
    for assertion in assertions:
        if not isinstance(assertion, dict):
            canonical_assertions.append(assertion)
            continue
        source = str(assertion.get("source", "")).strip()
        target = str(assertion.get("target", "")).strip()
        canonical_assertions.append(
            {
                **assertion,
                "relation": str(assertion.get("relation", "")).strip(),
                "source": resolve_ontology_concept(source, ontology) or source,
                "target": resolve_ontology_concept(target, ontology) or target,
            }
        )
    return members, canonical_assertions


def _build_ontology_keywords(concepts: list[str], ontology: dict) -> str:
    tokens = []
    grouped = group_concepts_by_type(concepts, ontology)
    for concept_type, concept_list in grouped.items():
        if concept_type not in tokens:
            tokens.append(concept_type)
        for concept in concept_list:
            if concept not in tokens:
                tokens.append(concept)
    return ", ".join(tokens)


def _build_ontology_extraction_guidance(global_config: dict, text: str = "") -> str:
    """Build compact, deterministic guidance for ontology-constrained extraction."""
    if not ontology_enabled(global_config):
        return (
            "No ontology is available. Extract free-form domain entities and relations "
            "from the text, keeping names consistent within the document."
        )

    ontology = global_config.get("ontology", {})
    mentioned = set(extract_ontology_mentions(text, ontology)) if text else set()
    mentioned.update(_infer_query_service_hints(text, ontology) if text else [])
    schema = global_config.get("ontology_schema", {}) or {}
    schema_types = list(schema.get("concept_types", []) or [])
    ontology_types = list(dict.fromkeys(
        info.get("type", "concept") for info in ontology.values()
    ))
    type_order = schema_types + [
        concept_type for concept_type in ontology_types
        if concept_type not in schema_types
    ]
    lines = [
        "Use the canonical concept IDs below as entity_name whenever the text matches a "
        "concept, alias, or synonym. Do not translate, capitalize, or rename canonical IDs.",
        "Create a high-order hyperedge only when a source-supported fact contains at least three distinct canonical concepts. "
        "For facts with fewer participants, retain their entities and supported typed relations without adding members.",
        "Do not infer a relation or concept that is not supported by the source text.",
        "Retain an explicitly stated operational state or guard when it qualifies an action in the same factual unit. "
        "Keep that state separate from unrelated conditions elsewhere in the passage, and preserve whether it is "
        "a trigger, a prerequisite, or an inclusive condition such as 'even during congestion'.",
    ]
    grouped = defaultdict(list)
    for concept, info in ontology.items():
        grouped[info.get("type", "concept")].append((concept, info))
    for concept_type in type_order:
        entries = grouped.get(concept_type, [])
        if not entries:
            continue
        rendered = []
        for concept, info in sorted(entries, key=lambda item: item[0]):
            aliases = (
                _unique_preserve_order(
                    list(info.get("aliases", [])) + list(info.get("synonyms", []))
                )
                if concept in mentioned
                else []
            )
            if aliases:
                rendered.append(f"{concept} (aliases: {', '.join(aliases)})")
            else:
                rendered.append(concept)
        lines.append(f"- {concept_type}: " + "; ".join(rendered))
    relation_signatures = schema.get("relation_signatures", {})
    if relation_signatures:
        lines.append(
            "For a directed relation explicitly supported by the text, emit a separate "
            '"Typed Relation" record using one of these names and type signatures:'
        )
        for relation_name, signature in relation_signatures.items():
            source_types = ", ".join(signature.get("source_types", []))
            target_types = ", ".join(signature.get("target_types", []))
            lines.append(
                f"- {relation_name}: ({source_types}) -> ({target_types})"
            )
    return "\n".join(lines)


def _build_compact_ontology_example(global_config: dict, delimiters: dict) -> str:
    """Create a compact example whose IDs and relation signature exist in this schema."""
    ontology = global_config.get("ontology", {}) or {}
    schema = global_config.get("ontology_schema", {}) or {}
    by_type = defaultdict(list)
    for concept_id, metadata in ontology.items():
        by_type[metadata.get("type", "concept")].append(concept_id)
    by_type = {
        concept_type: sorted(concept_ids)
        for concept_type, concept_ids in by_type.items()
    }

    relation_name = None
    source_id = target_id = None
    for candidate, signature in schema.get("relation_signatures", {}).items():
        source_types = signature.get("source_types", [])
        target_types = signature.get("target_types", [])
        source_candidates = [
            item for type_name in source_types for item in by_type.get(type_name, [])
        ]
        target_candidates = [
            item for type_name in target_types for item in by_type.get(type_name, [])
        ]
        if source_candidates and target_candidates:
            relation_name = candidate
            source_id = source_candidates[0]
            target_id = next(
                (item for item in target_candidates if item != source_id), None
            )
            if target_id:
                break

    all_concepts = sorted(ontology)
    service_id = (by_type.get("service") or all_concepts or [None])[0]
    member_ids = []
    for concept_id in (service_id, source_id, target_id, *all_concepts):
        if concept_id and concept_id not in member_ids:
            member_ids.append(concept_id)
        if len(member_ids) == 3:
            break
    if len(member_ids) < 3:
        return PROMPTS["entity_extraction_compact_example"].format(**delimiters)

    tuple_delimiter = delimiters["tuple_delimiter"]
    record_delimiter = delimiters["record_delimiter"]
    completion_delimiter = delimiters["completion_delimiter"]
    rows = [
        f'("Entity"{tuple_delimiter}{concept_id}{tuple_delimiter}{ontology[concept_id].get("type", "concept")}{tuple_delimiter}A canonical concept in this ontology.{tuple_delimiter}ontology example)'
        for concept_id in member_ids
    ]
    high_members = list(member_ids)
    if relation_name and source_id and target_id:
        rows.append(
            f'("Typed Relation"{tuple_delimiter}{relation_name}{tuple_delimiter}{source_id}{tuple_delimiter}{target_id}{tuple_delimiter}The source text supports this typed relation.{tuple_delimiter}schema relation{tuple_delimiter}9)'
        )
    rows.append(
        f'("High-order Hyperedge"{tuple_delimiter}'
        + tuple_delimiter.join(high_members)
        + f'{tuple_delimiter}These concepts form one source-supported fact.{tuple_delimiter}schema-grounded fact{tuple_delimiter}network knowledge{tuple_delimiter}9)'
    )
    return record_delimiter.join(rows) + completion_delimiter


def _canonicalize_extracted_entity_name(name: str, global_config: dict | None) -> str:
    cleaned = clean_str(name)
    if global_config and ontology_enabled(global_config):
        canonical = resolve_ontology_concept(
            cleaned,
            global_config.get("ontology", {}),
        )
        if canonical:
            return canonical
    return cleaned.upper()


def _extract_text_unit_concepts(text_unit: dict, ontology: dict) -> list[str]:
    metadata_concepts = (
        text_unit.get("concepts")
        or text_unit.get("ontology_concepts")
        or []
    )
    concepts = _normalize_concept_list(metadata_concepts, ontology)
    text_mentions = extract_ontology_mentions(text_unit.get("content", ""), ontology)
    return _unique_preserve_order(concepts + text_mentions)


def _matched_rule_states(concepts, query_states, ontology):
    """Identify reachable evidence about an explicit state and a control action."""
    matched = query_states.intersection(concepts)
    if matched and any(ontology.get(concept, {}).get("type") == "action" for concept in concepts):
        return matched
    return set()


def _retrieval_query_concepts(query, ontology, global_config):
    concepts = set(extract_ontology_concepts(query, ontology))
    if global_config.get("retrieval_state_aware") and global_config.get("retrieval_state_cues"):
        concepts.update(infer_network_state_cues(query, ontology))
    return concepts


def _order_concepts_by_query_mention(query: str, concepts: list[str], ontology: dict) -> list[str]:
    """Keep explicit query concepts in the order in which their names occur."""
    lowered_query = str(query or "").casefold()

    def first_position(concept):
        info = ontology.get(concept, {})
        names = [concept] + list(info.get("aliases", []) or []) + list(
            info.get("synonyms", []) or []
        )
        positions = [
            lowered_query.find(str(name).casefold())
            for name in names
            if name and lowered_query.find(str(name).casefold()) >= 0
        ]
        return min(positions) if positions else len(lowered_query)

    return sorted(
        _unique_preserve_order(concepts),
        key=lambda concept: (first_position(concept), str(concept)),
    )


def _match_tokens(value: str) -> set[str]:
    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "for", "from", "in", "is",
        "of", "on", "or", "the", "to", "traffic", "service", "flow", "flows",
    }
    tokens = []
    for token in re.findall(r"[a-zA-Z0-9_]+", str(value).lower()):
        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        if token and token not in stopwords:
            tokens.append(token)
    return set(tokens)


def _infer_query_service_hints(query: str, ontology: dict) -> list[str]:
    if not query or not ontology:
        return []
    query_lower = str(query).lower()
    explicit_services = [
        concept
        for concept in extract_ontology_mentions(query, ontology)
        if ontology.get(concept, {}).get("type") == "service"
    ]
    if explicit_services:
        # Do not combine service words from distant clauses into a new label.
        # For example, "differentiated assurance ... emergency command" must
        # not be reinterpreted as the separate "emergency assurance" service.
        # A second service can use an abbreviated local phrase ('UAV video')
        # next to an exact phrase for the first one. Retain such a candidate
        # only when two consecutive name words, including a distinctive word,
        # actually occur together in the query.
        service_names = {}
        frequencies = Counter()
        for concept, info in ontology.items():
            if info.get("type") != "service":
                continue
            names = [concept.removesuffix("_service").replace("_", " ")] + list(info.get("aliases", []) or []) + list(info.get("synonyms", []) or [])
            word_lists = [re.findall(r"[a-z0-9]+", str(name).casefold()) for name in names]
            service_names[concept] = word_lists
            frequencies.update({word for words in word_lists for word in words})
        query_words = " " + " ".join(re.findall(r"[a-z0-9]+", query_lower)) + " "
        for concept, word_lists in service_names.items():
            if concept in explicit_services:
                continue
            if any(
                " " + " ".join(words[i:i + 2]) + " " in query_words
                and any(frequencies[word] == 1 for word in words[i:i + 2])
                for words in word_lists for i in range(len(words) - 1)
            ):
                explicit_services.append(concept)
        return _order_concepts_by_query_mention(query, explicit_services, ontology)[:3]
    query_tokens = _match_tokens(query)
    service_token_frequency = Counter()
    service_name_tokens = {}
    for concept, info in ontology.items():
        if info.get("type") != "service":
            continue
        tokens = set()
        for name in [concept] + info.get("aliases", []) + info.get("synonyms", []):
            tokens.update(_match_tokens(name))
        service_name_tokens[concept] = tokens
        service_token_frequency.update(tokens)
    scored = []
    for concept, info in ontology.items():
        if info.get("type") != "service":
            continue
        names = [concept] + info.get("aliases", []) + info.get("synonyms", [])
        best_score = 0.0
        for name in names:
            if not name:
                continue
            name_lower = str(name).lower()
            if name_lower in query_lower:
                best_score = max(best_score, 3.0)
            name_tokens = _match_tokens(name)
            if name_tokens:
                overlap = len(name_tokens & query_tokens) / len(name_tokens)
                best_score = max(best_score, overlap)
        distinctive_overlap = {
            token
            for token in service_name_tokens.get(concept, set()) & query_tokens
            if service_token_frequency[token] == 1
        }
        if best_score >= 0.5:
            scored.append((concept, best_score, len(distinctive_overlap)))
    scored.sort(key=lambda item: (item[1], item[2], item[0]), reverse=True)
    if not scored:
        return []
    best_score = scored[0][1]
    filtered = [
        item
        for item in scored
        if item[1] >= max(0.75, best_score - 0.2) or item[2] > 0
    ]
    return [concept for concept, _, _ in filtered[:3]]


def query_concept_groups(query, ontology):
    concepts = _unique_preserve_order(
        extract_ontology_concepts(query, ontology)
        + _infer_query_service_hints(query, ontology)
    )
    return group_concepts_by_type(concepts, ontology)


def _ontology_item_score(
    query: str,
    concepts: list[str],
    ontology: dict,
    original_rank: int,
    content: str = "",
    hyperedges: list | None = None,
) -> float:
    """Score an already retrieved item without using any gold annotations.

    The score combines explicit ontology matches, higher-order co-occurrence,
    lightweight lexical evidence, and the original retriever rank.  It is used
    only to rank the candidate pool returned by the retrieval channels.
    """
    query_services = set(_infer_query_service_hints(query, ontology))
    query_concepts = set(extract_ontology_concepts(query, ontology)) | query_services
    item_concepts = set(_normalize_concept_list(concepts, ontology))
    overlap = query_concepts & item_concepts
    type_weights = {
        "service": 8.0,
        "constraint": 5.0,
        "action": 3.0,
        "resource": 2.0,
    }
    score = sum(
        type_weights.get(ontology.get(concept, {}).get("type"), 1.0)
        for concept in overlap
    )
    score += 8.0 * len(query_services & item_concepts)

    max_edge_overlap = 0
    max_edge_type_coverage = 0
    for edge in hyperedges or []:
        if isinstance(edge, (list, tuple, set)):
            edge_concepts = set(_normalize_concept_list(edge, ontology))
            edge_overlap = len(query_concepts & edge_concepts)
            max_edge_overlap = max(max_edge_overlap, edge_overlap)
            if edge_overlap:
                edge_types = {
                    ontology.get(concept, {}).get("type")
                    for concept in edge_concepts
                    if ontology.get(concept, {}).get("type")
                }
                max_edge_type_coverage = max(
                    max_edge_type_coverage, len(edge_types)
                )
    score += 3.0 * max_edge_overlap
    if max_edge_overlap >= 2:
        score += 3.0
    if max_edge_type_coverage >= 3:
        score += 1.5 * (max_edge_type_coverage - 2)

    query_tokens = _match_tokens(query)
    if query_tokens and content:
        score += 3.0 * len(query_tokens & _match_tokens(content)) / len(query_tokens)

    # Keep the underlying vector rank as a weak tie-breaker rather than
    # replacing it with graph degree.
    score += 2.0 / (original_rank + 1)
    return score


DEFAULT_HYPEREDGE_RERANK_WEIGHTS = {
    "jaccard": 0.40,
    "semantic_completeness": 0.30,
    "edge_weight": 0.20,
    "structural_rank": 0.10,
}


def _resolve_hyperedge_rerank_weights(raw_weights=None):
    """Return normalized, explicit weights for the paper's edge ranker."""
    weights = dict(DEFAULT_HYPEREDGE_RERANK_WEIGHTS)
    if isinstance(raw_weights, dict):
        for key in weights:
            if key in raw_weights:
                weights[key] = max(0.0, float(raw_weights[key]))
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("At least one hyperedge reranking weight must be positive.")
    return {key: value / total for key, value in weights.items()}


def _explicit_hyperedge_rerank_score(
    query: str,
    edge: dict,
    ontology: dict,
    original_rank: int,
    weights=None,
):
    """Score an edge with the documented four-term ranking formula.

    S(e,q) = alpha * Jaccard(Ce,Cq) + beta * completeness(e)
             + gamma * normalized_weight(e) + delta * rank_prior(e).
    All feature values and normalized coefficients are emitted with the result
    so a reported ranking can be reconstructed without access to the process.
    """
    weights = _resolve_hyperedge_rerank_weights(weights)
    query_concepts = set(extract_ontology_concepts(query, ontology)) | set(
        _infer_query_service_hints(query, ontology)
    )
    entity_set = edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or []
    edge_concepts = set(_normalize_concept_list(entity_set, ontology))
    jaccard = _set_jaccard(query_concepts, edge_concepts)
    ontology_types = {
        ontology.get(concept, {}).get("type")
        for concept in edge_concepts
        if ontology.get(concept, {}).get("type")
    }
    type_universe = {
        info.get("type") for info in ontology.values() if info.get("type")
    }
    semantic_completeness = (
        len(ontology_types) / len(type_universe) if type_universe else 0.0
    )
    raw_weight = float(edge.get("weight", 0.0) or 0.0)
    normalized_weight = max(0.0, raw_weight) / (1.0 + max(0.0, raw_weight))
    rank_prior = 1.0 / (1.0 + max(0, int(original_rank)))
    features = {
        "jaccard": jaccard,
        "semantic_completeness": semantic_completeness,
        "edge_weight": normalized_weight,
        "structural_rank": rank_prior,
    }
    score = sum(weights[key] * features[key] for key in weights)
    return score, features, weights


def _hyperedge_arity(edge: dict) -> int:
    entity_set = edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or []
    try:
        return int(edge.get("arity") or len(entity_set))
    except (TypeError, ValueError):
        return len(entity_set)


def _is_primary_high_order_edge(edge: dict) -> bool:
    return _hyperedge_arity(edge) >= 3 and not bool(edge.get("is_auxiliary", False))


def _select_hyperedge_mix(edges: list[dict], limit: int, high_order_ratio: float) -> list[dict]:
    """Retain a controlled high-order/pairwise mix without changing total budget."""
    if limit <= 0 or len(edges) <= limit:
        return edges[:limit] if limit > 0 else edges
    ratio = max(0.0, min(float(high_order_ratio), 1.0))
    high_order = [edge for edge in edges if _is_primary_high_order_edge(edge)]
    target_high_order = min(len(high_order), int(round(limit * ratio)))
    selected = high_order[:target_high_order]
    selected_ids = {tuple(edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or []) for edge in selected}
    for edge in edges:
        edge_id = tuple(edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or [])
        if edge_id in selected_ids:
            continue
        selected.append(edge)
        selected_ids.add(edge_id)
        if len(selected) >= limit:
            break
    return selected


def _select_dual_structural_edges(
    edges: list[dict],
    limit: int,
    high_order_ratio: float,
    edge_channel_ratio: float,
    retrieval_channel: str,
) -> list[dict]:
    """Use relation-channel edges as structural anchors and node edges as fallback."""
    if retrieval_channel != "dual":
        return _select_hyperedge_mix(edges, limit, high_order_ratio)
    ratio = max(0.0, min(float(edge_channel_ratio), 1.0))
    target_edge_channel = min(
        limit,
        int(round(limit * ratio)),
    )
    relation_edges = [
        edge
        for edge in edges
        if "edge" in set(edge.get("retrieval_channels", []) or [])
    ]
    selected = _select_hyperedge_mix(
        relation_edges,
        target_edge_channel,
        high_order_ratio,
    )
    selected_ids = {
        tuple(edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or [])
        for edge in selected
    }
    if len(selected) < limit:
        remaining = [
            edge
            for edge in edges
            if tuple(edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or [])
            not in selected_ids
        ]
        supplements = _select_hyperedge_mix(
            remaining,
            limit - len(selected),
            high_order_ratio,
        )
        selected.extend(supplements)
    return selected[:limit]


def _set_jaccard(left: set, right: set) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _select_diverse_text_units(
    scored_entries: list[tuple[float, int, dict]],
    budget: int,
    query: str,
    ontology: dict,
    global_config: dict,
) -> tuple[list[dict], dict]:
    """Select a bounded, channel-balanced evidence set using query coverage and novelty."""
    if budget <= 0:
        return [item for _, _, item in scored_entries], {}

    query_service_list = _infer_query_service_hints(query, ontology)
    query_services = set(query_service_list)
    query_concepts = _retrieval_query_concepts(query, ontology, global_config) | query_services
    non_service_query_concepts = query_concepts - query_services
    item_features = {}
    for score, original_rank, item in scored_entries:
        item_id = str(
            item.get("chunk_id")
            or item.get("source_context_id")
            or item.get("storage_chunk_id")
            or original_rank
        )
        concepts = set(_extract_text_unit_concepts(item, ontology))
        concept_types = {
            ontology.get(concept, {}).get("type")
            for concept in concepts
            if ontology.get(concept, {}).get("type")
        }
        item_features[item_id] = {
            "score": float(score),
            "rank": original_rank,
            "item": item,
            "concepts": concepts,
            "types": concept_types,
            "tokens": _match_tokens(item.get("content", "")),
            "channels": set(item.get("retrieval_channels", []) or []),
        }

    remaining = list(item_features.values())
    selected = []
    covered_concepts = set()
    covered_types = set()
    service_mismatch_filtered = 0
    state_evidence_selected = 0
    if query_services and not global_config.get("skip_text_service_gate", False):
        service_relevant = [
            item
            for item in remaining
            if (item["concepts"] & query_services)
            or (
                not any(
                    ontology.get(concept, {}).get("type") == "service"
                    for concept in item["concepts"]
                )
                and bool(item["concepts"] & non_service_query_concepts)
            )
        ]
        if any(item["concepts"] & query_services for item in service_relevant):
            service_mismatch_filtered = len(remaining) - len(service_relevant)
            remaining = service_relevant

    policy_aware = global_config.get("policy_aware_retrieval", False)
    if policy_aware:
        # Lexical evidence is local to text selection. It never changes the
        # four coefficients or the score of a primary hyperedge.
        text_relevance(_match_tokens(query.split("\nOntology concepts mentioned:")[0]), remaining)
        for candidate in remaining:
            candidate["score"] += candidate["lexical"]

    def utility(candidate: dict) -> tuple:
        max_concept_overlap = max(
            (_set_jaccard(candidate["concepts"], item["concepts"]) for item in selected),
            default=0.0,
        )
        max_token_overlap = max(
            (_set_jaccard(candidate["tokens"], item["tokens"]) for item in selected),
            default=0.0,
        )
        new_query_concepts = (
            candidate["concepts"] & query_concepts
        ) - covered_concepts
        new_types = candidate["types"] - covered_types
        value = (
            candidate["score"]
            + 2.5 * len(new_query_concepts)
            + 0.75 * len(new_types)
            - 2.0 * max_concept_overlap
            - 0.5 * max_token_overlap
        )
        item_id = str(
            candidate["item"].get("chunk_id")
            or candidate["item"].get("source_context_id")
            or candidate["rank"]
        )
        return value, -candidate["rank"], item_id

    def choose_from(pool: list[dict]) -> bool:
        if not pool or len(selected) >= budget:
            return False
        chosen = max(pool, key=utility)
        remaining.remove(chosen)
        selected.append(chosen)
        covered_concepts.update(chosen["concepts"])
        covered_types.update(chosen["types"])
        return True

    if global_config.get("retrieval_state_aware", False):
        query_states = {
            concept for concept in query_concepts
            if ontology.get(concept, {}).get("type") == "state"
        }
        covered_rule_states = set()
        for state in sorted(query_states):
            if state in covered_rule_states:
                continue
            pool = [
                item for item in remaining
                if _matched_rule_states(item["concepts"], {state}, ontology)
            ]
            if choose_from(pool):
                state_evidence_selected += 1
                covered_rule_states.update(
                    _matched_rule_states(selected[-1]["concepts"], query_states, ontology)
                )

    retrieval_channel = global_config.get("retrieval_channel", "dual")
    minimum_per_channel = min(
        max(int(global_config.get("retrieval_dual_channel_min_evidence", 2) or 0), 0),
        budget // 2,
    )
    if retrieval_channel == "dual" and minimum_per_channel > 0:
        for channel in ["edge", "node"]:
            for _ in range(minimum_per_channel):
                exclusive = [
                    item
                    for item in remaining
                    if item["channels"] == {channel}
                ]
                channel_pool = exclusive or [
                    item for item in remaining if channel in item["channels"]
                ]
                if not choose_from(channel_pool):
                    break

    while remaining and len(selected) < budget:
        choose_from(remaining)

    if policy_aware:
        # Channel quotas affect inclusion, but need not put the edge channel
        # before the strongest source in the generation context.
        selected.sort(key=lambda row: -row["score"])

    output = []
    for candidate in selected:
        item = dict(candidate["item"])
        item["retrieval_score"] = round(candidate["score"], 6)
        output.append(item)
    diagnostics = {
        "selected_text_units": len(output),
        "selected_node_channel": sum(
            1 for item in selected if "node" in item["channels"]
        ),
        "selected_edge_channel": sum(
            1 for item in selected if "edge" in item["channels"]
        ),
        "selected_shared_channel": sum(
            1 for item in selected if {"node", "edge"}.issubset(item["channels"])
        ),
        "covered_query_concepts": sorted(covered_concepts & query_concepts),
        "covered_ontology_types": sorted(covered_types),
        "query_services": query_service_list,
        "text_units_removed_for_service_mismatch": service_mismatch_filtered,
    }
    if global_config.get("retrieval_state_aware", False):
        diagnostics["text_units_selected_for_state_and_action"] = state_evidence_selected
    return output, diagnostics


def _apply_retrieval_budget_and_rerank(query: str, payload: dict, global_config: dict) -> dict:
    budget = int(global_config.get("retrieval_evidence_budget", 0) or 0)
    paper_retrieval = global_config.get("paper_retrieval", False)
    hyperedge_rerank_mode = str(
        global_config.get("hyperedge_rerank_mode", "weighted") or "weighted"
    ).lower()
    rerank_enabled = bool(
        global_config.get("ontology_rerank_enabled", False)
        and ontology_enabled(global_config)
    )
    if budget <= 0 and not rerank_enabled:
        return payload

    ontology = global_config.get("ontology", {})
    ranked_payload = dict(payload)
    text_units = list(payload.get("text_units", []) or [])
    entities = list(payload.get("entities", []) or [])
    hyperedges = list(payload.get("hyperedges", []) or [])
    ranked_payload["retrieval_diagnostics"] = {
        "candidate_text_units": len(text_units),
        "candidate_entities": len(entities),
        "candidate_hyperedges": len(hyperedges),
        "evidence_budget": budget,
        "ontology_rerank_enabled": rerank_enabled,
        "text_query_concept_filter_enabled": bool(
            paper_retrieval
            and global_config.get("retrieval_text_query_concept_filter", False)
        ),
        "text_units_removed_for_zero_query_concept_overlap": 0,
        "hyperedges_removed_for_service_mismatch": 0,
        "hyperedge_rerank_mode": hyperedge_rerank_mode,
        "diverse_fusion_enabled": bool(
            global_config.get("retrieval_diversity_enabled", True)
        ),
        "high_order_ratio": float(
            global_config.get("retrieval_high_order_ratio", 0.7)
        ),
        "hyperedge_ranking_formula": {
            "weighted": (
                "alpha*Jaccard(Ce,Cq) + beta*ontology_type_coverage "
                "+ gamma*normalized_edge_weight + delta*retrieval_rank_prior"
            ),
            "jaccard": "Jaccard(Ce,Cq), descending; original candidate order breaks ties",
            "structural": "hyperedge_degree descending, edge_weight descending, original candidate order breaks ties",
        }.get(hyperedge_rerank_mode, "unknown"),
        "hyperedge_ranking_feature_definitions": {
            "jaccard": "|Cq intersect Ce| / |Cq union Ce|",
            "semantic_completeness": (
                "ontology type coverage: distinct ontology types represented in the edge "
                "divided by the number of types in the ontology"
            ),
            "edge_weight": "max(0, w(e)) / (1 + max(0, w(e)))",
            "structural_rank": (
                "initial retrieval-rank prior 1/(k_e+1); this feature is not hyperedge degree"
            ),
        },
        "hyperedge_tie_break_rule": {
            "weighted": (
                "score descending; cardinality descending; original fused order"
                if paper_retrieval else
                "score descending; primary non-auxiliary hyperedges with arity >= 3 first; "
                "then higher arity first; then original candidate order"
            ),
            "jaccard": "Jaccard descending; original candidate order",
            "structural": "edge rank descending; edge weight descending; original candidate order",
        }.get(hyperedge_rerank_mode, "unknown"),
        "hyperedge_ranking_weights": (
            {"jaccard": 1.0, "semantic_completeness": 0.0, "edge_weight": 0.0, "structural_rank": 0.0}
            if hyperedge_rerank_mode == "jaccard"
            else _resolve_hyperedge_rerank_weights(
                global_config.get("hyperedge_rerank_weights")
            )
            if hyperedge_rerank_mode == "weighted"
            else None
        ),
    }

    scored_text_units = [
        (2.0 / (index + 1), index, item)
        for index, item in enumerate(text_units)
    ]

    if rerank_enabled:
        query_states = {
            concept for concept in _retrieval_query_concepts(query, ontology, global_config)
            if ontology.get(concept, {}).get("type") == "state"
        } if global_config.get("retrieval_state_aware", False) else set()
        if global_config.get("retrieval_state_cues", False):
            ranked_payload["retrieval_diagnostics"]["query_states"] = sorted(query_states)
        scored_text_units = []
        for index, item in enumerate(text_units):
            score = _ontology_item_score(
                query,
                _extract_text_unit_concepts(item, ontology),
                ontology,
                index,
                content=item.get("content", ""),
                hyperedges=(
                    item.get("hyperedges")
                    or item.get("ontology_hyperedges")
                    or []
                ),
            )
            scored_text_units.append((score, index, item))
        minimum_score = float(
            global_config.get("ontology_rerank_min_score", 2.0) or 0.0
        )
        filtered_text_units = [
            entry for entry in scored_text_units
            if entry[0] > minimum_score or (
                query_states and _matched_rule_states(
                    _extract_text_unit_concepts(entry[2], ontology), query_states, ontology
                )
            )
        ]
        if filtered_text_units:
            scored_text_units = filtered_text_units
        scored_text_units.sort(
            key=lambda entry: (
                -entry[0],
                str(entry[2].get("chunk_id", "")),
            )
        )
        text_units = [item for _, _, item in scored_text_units]

        if hyperedge_rerank_mode == "structural":
            scored_hyperedges = []
            for index, edge in enumerate(hyperedges):
                scored_edge = dict(edge)
                try:
                    structural_degree = int(float(edge.get("rank", 0) or 0))
                except (TypeError, ValueError):
                    structural_degree = 0
                try:
                    edge_weight = float(edge.get("weight", 0.0) or 0.0)
                except (TypeError, ValueError):
                    edge_weight = 0.0
                scored_edge["rerank_method"] = "structural_priority"
                scored_edge["structural_degree"] = structural_degree
                scored_hyperedges.append(
                    (structural_degree, edge_weight, index, scored_edge)
                )
            scored_hyperedges.sort(
                key=lambda item: (-item[0], -item[1], item[2])
            )
            hyperedges = [item[3] for item in scored_hyperedges]
        elif hyperedge_rerank_mode in {"weighted", "jaccard"}:
            rerank_weights = global_config.get("hyperedge_rerank_weights")
            if hyperedge_rerank_mode == "jaccard":
                rerank_weights = {
                    "jaccard": 1.0,
                    "semantic_completeness": 0.0,
                    "edge_weight": 0.0,
                    "structural_rank": 0.0,
                }
            scored_hyperedges = []
            for index, edge in enumerate(hyperedges):
                score, features, weights = _explicit_hyperedge_rerank_score(
                    query,
                    edge,
                    ontology,
                    index,
                    rerank_weights,
                )
                scored_edge = dict(edge)
                if paper_retrieval:
                    scored_edge["initial_retrieval_rank"] = index
                    scored_edge["rerank_score"] = score
                    scored_edge["rerank_features"] = features
                else:
                    scored_edge["rerank_score"] = round(score, 8)
                    scored_edge["rerank_features"] = {
                        key: round(value, 8) for key, value in features.items()
                    }
                scored_edge["rerank_weights"] = weights
                scored_hyperedges.append((score, index, scored_edge))
            if hyperedge_rerank_mode == "jaccard":
                scored_hyperedges.sort(key=lambda item: (-item[0], item[1]))
            elif paper_retrieval:
                scored_hyperedges.sort(
                    key=lambda item: (-item[0], -_hyperedge_arity(item[2]), item[1])
                )
            else:
                scored_hyperedges.sort(
                    key=lambda item: (
                        -item[0],
                        -int(_is_primary_high_order_edge(item[2])),
                        -_hyperedge_arity(item[2]),
                        item[1],
                    )
                )
            hyperedges = [item for _, _, item in scored_hyperedges]
        else:
            raise ValueError(
                "hyperedge_rerank_mode must be one of: weighted, jaccard, structural"
            )

        if paper_retrieval and global_config.get("policy_aware_retrieval"):
            eligible, hyperedges, blocked = filter_joint_sources(query, text_units, hyperedges, ontology)
            ranked_payload["retrieval_diagnostics"]["missing_joint_services_by_chunk"] = blocked
            text_units = eligible
            scored_text_units = [entry for entry in scored_text_units
                                 if entry[2].get("storage_chunk_id") not in blocked]

        query_service_set = set(_infer_query_service_hints(query, ontology))
        if query_service_set:
            query_concepts = _retrieval_query_concepts(query, ontology, global_config) | query_service_set
            non_service_query_concepts = query_concepts - query_service_set
            service_relevant_edges = []
            for edge in hyperedges:
                members = set(_normalize_concept_list(
                    edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or [],
                    ontology,
                ))
                member_services = {
                    concept
                    for concept in members
                    if ontology.get(concept, {}).get("type") == "service"
                }
                if member_services & query_service_set or (
                    not member_services
                    and bool(members & non_service_query_concepts)
                ):
                    service_relevant_edges.append(edge)
            if any(
                query_service_set & set(_normalize_concept_list(
                    edge.get("entity_set") or edge.get("id_set") or edge.get("src_tgt") or [],
                    ontology,
                ))
                for edge in service_relevant_edges
            ):
                ranked_payload["retrieval_diagnostics"][
                    "hyperedges_removed_for_service_mismatch"
                ] = len(hyperedges) - len(service_relevant_edges)
                hyperedges = service_relevant_edges

        query_concepts = set(extract_ontology_concepts(query, ontology)) | set(
            _infer_query_service_hints(query, ontology)
        )
        relevant_hyperedges = (
            hyperedges if paper_retrieval and budget <= 0 else hyperedges[: max(1, 2 * budget)]
        )
        edge_concepts = {
            concept
            for edge in relevant_hyperedges
            for concept in _normalize_concept_list(edge.get("entity_set", []), ontology)
        }
        entities = sorted(
            enumerate(entities),
            key=lambda pair: (
                -(
                    10.0
                    if (resolve_ontology_concept(pair[1].get("entity_name", ""), ontology)
                        or pair[1].get("entity_name"))
                    in query_concepts
                    else 2.0
                    if (resolve_ontology_concept(pair[1].get("entity_name", ""), ontology)
                        or pair[1].get("entity_name"))
                    in edge_concepts
                    else 0.0
                ),
                pair[0],
            ),
        )
        entities = [item for _, item in entities]

    if paper_retrieval and global_config.get(
        "retrieval_text_query_concept_filter", False
    ):
        query_text_concepts = set(extract_ontology_concepts(query, ontology)) | set(
            _infer_query_service_hints(query, ontology)
        )
        if query_text_concepts:
            linked_sources = set()
            if global_config.get("policy_aware_retrieval"):
                # A rule may refer back to a service without naming it again.
                # Allow only sources attached to that service by a primary edge.
                services = explicit_services(query, ontology)
                linked_sources = {
                    chunk_id for edge in hyperedges
                    if not edge.get("is_auxiliary") and services.intersection(edge.get("entity_set", []))
                    for chunk_id in edge.get("source_chunk_ids", [])
                }
            concept_matched_units = [
                entry
                for entry in scored_text_units
                if entry[2].get("storage_chunk_id") in linked_sources
                or set(extract_ontology_mentions(
                    str(entry[2].get("content", "")), ontology
                ))
                & query_text_concepts
            ]
            if concept_matched_units:
                ranked_payload["retrieval_diagnostics"][
                    "text_units_removed_for_zero_query_concept_overlap"
                ] = len(scored_text_units) - len(concept_matched_units)
                scored_text_units = concept_matched_units

    if budget > 0:
        if global_config.get("retrieval_diversity_enabled", True):
            text_units, diversity_diagnostics = _select_diverse_text_units(
                scored_text_units,
                budget,
                query,
                ontology,
                global_config,
            )
            ranked_payload["retrieval_diagnostics"].update(
                diversity_diagnostics
            )
        else:
            text_units = text_units[:budget]
        structural_budget = max(budget, 2 * budget)
        entities = entities[:structural_budget]
        if paper_retrieval:
            hyperedges = hyperedges[:structural_budget]
        else:
            hyperedges = _select_dual_structural_edges(
                hyperedges,
                structural_budget,
                global_config.get("retrieval_high_order_ratio", 0.7),
                global_config.get("retrieval_edge_structural_ratio", 1.0),
                global_config.get("retrieval_channel", "dual"),
            )

    ranked_payload["text_units"] = text_units
    ranked_payload["entities"] = entities
    ranked_payload["hyperedges"] = hyperedges
    return ranked_payload


def _extract_ontology_facts_from_chunk(chunk_dp: dict, chunk_key: str, global_config: dict):
    if not ontology_enabled(global_config):
        return defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), False

    ontology = global_config.get("ontology", {})
    fact_mode = global_config.get("ontology_fact_source_mode", "llm")
    if fact_mode == "llm":
        return defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), False

    metadata_concepts = chunk_dp.get("concepts") or chunk_dp.get("ontology_concepts") or []
    metadata_hyperedges = chunk_dp.get("hyperedges") or chunk_dp.get("ontology_hyperedges") or []
    if fact_mode == "annotations":
        concepts = _normalize_concept_list(metadata_concepts, ontology)
    else:
        concepts = _normalize_concept_list(metadata_concepts, ontology)
        if not concepts:
            concepts = extract_ontology_mentions(chunk_dp.get("content", ""), ontology)

    explicit_edges = []
    primary_arity = int(
        global_config.get("ontology_schema", {})
        .get("hyperedge_rules", {})
        .get("min_primary_arity", 3)
    )
    for edge in metadata_hyperedges:
        if global_config.get("paper_retrieval", False) and isinstance(edge, dict) and edge.get("is_auxiliary"):
            continue
        normalized_edge, relation_assertions = _edge_members_and_assertions(edge, ontology)
        temporal_observations = (
            list(edge.get("temporal_observations") or [])
            if isinstance(edge, dict)
            else []
        )
        normalized_record = {
            "entity_set": normalized_edge,
            "relation_assertions": relation_assertions,
            "temporal_observations": temporal_observations,
        }
        validation = validate_hyperedge(
            normalized_record,
            ontology,
            global_config.get("ontology_schema", {}),
            primary=len(normalized_edge) >= primary_arity,
        )
        if (
            global_config.get("enforce_ontology_schema", False)
            and not validation["valid"]
        ):
            logger.warning(
                "Rejected annotated hyperedge from %s: %s",
                chunk_key,
                "; ".join(validation["reasons"]),
            )
            continue
        if len(normalized_edge) >= 2:
            explicit_edges.append(
                {
                    "entity_set": normalized_edge,
                    "relation_assertions": relation_assertions,
                    "temporal_observations": temporal_observations,
                }
            )

    if not explicit_edges and fact_mode in {"ontology_match", "hybrid"} and len(concepts) >= 2:
        explicit_edges.append(concepts)

    if not concepts and not explicit_edges:
        return defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), False

    maybe_nodes = defaultdict(list)
    maybe_edges = defaultdict(list)
    maybe_edges_low = defaultdict(list)
    maybe_edges_high = defaultdict(list)

    additional_properties = []
    if chunk_dp.get("constraints"):
        additional_properties.extend(chunk_dp.get("constraints", []))
    if chunk_dp.get("category"):
        additional_properties.append(f"category: {chunk_dp['category']}")

    for concept in concepts:
        concept_type = ontology.get(concept, {}).get("type", "concept").upper()
        maybe_nodes[concept].append(
            dict(
                entity_name=concept,
                entity_type=concept_type,
                description=build_concept_description(concept, ontology),
                source_id=chunk_key,
                additional_properties=additional_properties,
            )
        )

    for edge_record in explicit_edges:
        if isinstance(edge_record, dict):
            edge_concepts = edge_record.get("entity_set", [])
            relation_assertions = edge_record.get("relation_assertions", [])
        else:
            edge_concepts = edge_record
            relation_assertions = []
        keywords = _build_ontology_keywords(edge_concepts, ontology)
        edge_payload = dict(
            entityN=edge_concepts,
            weight=1.0,
            description=chunk_dp.get("content", ""),
            keywords=keywords,
            source_id=chunk_key,
            level_hg="High-order Hyperedge" if len(edge_concepts) > 2 else "Low-order Hyperedge",
            relation_origin="ontology_annotation",
            is_auxiliary=False,
            relation_assertions=relation_assertions,
            temporal_observations=edge_record.get("temporal_observations", [])
            if isinstance(edge_record, dict)
            else [],
        )
        edge_key = tuple(sorted(edge_concepts))
        maybe_edges[edge_key].append(edge_payload)
        if len(edge_concepts) > 2:
            maybe_edges_high[edge_key].append(edge_payload)
            if not global_config.get("pairwise_projection_enabled", True):
                continue
            for pair in combinations(edge_concepts, 2):
                pair_list = list(pair)
                pair_members = set(pair_list)
                pair_assertions = [
                    assertion
                    for assertion in relation_assertions
                    if isinstance(assertion, dict)
                    and assertion.get("source") in pair_members
                    and assertion.get("target") in pair_members
                ]
                pair_payload = dict(
                    entityN=pair_list,
                    weight=0.8,
                    description=chunk_dp.get("content", ""),
                    keywords=_build_ontology_keywords(pair_list, ontology),
                    source_id=chunk_key,
                    level_hg="Low-order Hyperedge",
                    relation_origin="pairwise_projection",
                    is_auxiliary=True,
                    relation_assertions=pair_assertions,
                )
                pair_key = tuple(sorted(pair_list))
                maybe_edges[pair_key].append(pair_payload)
                maybe_edges_low[pair_key].append(pair_payload)
        else:
            maybe_edges_low[edge_key].append(edge_payload)

    return maybe_nodes, maybe_edges, maybe_edges_low, maybe_edges_high, True


def _extract_rule_based_query_keywords(query: str, global_config: dict, include_relations: bool = True):
    ontology = global_config.get("ontology", {})
    if global_config.get("keyword_extraction_mode") == "query_rule" or not ontology:
        return query, query if include_relations else ""
    concepts = _unique_preserve_order(
        extract_ontology_concepts(query, ontology)
        + _infer_query_service_hints(query, ontology)
    )
    if global_config.get("retrieval_state_aware") and global_config.get("retrieval_state_cues"):
        concepts = _unique_preserve_order(concepts + sorted(infer_network_state_cues(query, ontology)))
    grouped = group_concepts_by_type(concepts, ontology)

    entity_candidates = (
        grouped.get("service", [])
        + grouped.get("resource", [])
        + grouped.get("concept", [])
    )
    relation_candidates = (
        grouped.get("constraint", [])
        + grouped.get("action", [])
        + grouped.get("service", [])
    )
    if global_config.get("paper_retrieval", False):
        relation_candidates += grouped.get("state", []) + grouped.get("metric", [])
    elif global_config.get("retrieval_state_aware", False):
        states = grouped.get("state", [])
        entity_candidates = states + entity_candidates
        relation_candidates = states + relation_candidates + grouped.get("metric", [])

    if not entity_candidates and concepts:
        entity_candidates = concepts
    if not relation_candidates and concepts:
        relation_candidates = concepts

    if entity_candidates:
        entity_keywords = apply_ontology_to_keywords(", ".join(entity_candidates), global_config)
    else:
        entity_keywords = query

    if include_relations:
        if relation_candidates:
            relation_keywords = apply_ontology_to_keywords(", ".join(relation_candidates), global_config)
        else:
            relation_keywords = query if concepts or global_config.get("paper_retrieval", False) else ""
    else:
        relation_keywords = ""

    return entity_keywords, relation_keywords

# summarize the descriptions of the entity
async def _handle_entity_summary(
    entity_or_relation_name: str,
    description: str,
    global_config: dict,
) -> str:
    if global_config.get("skip_llm_summarization", False):
        return description
    use_llm_func: callable = global_config["llm_model_func"]
    llm_max_tokens = global_config["llm_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["entity_summary_to_max_tokens"] # 500

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return description
    prompt_template = PROMPTS["summarize_entity_descriptions"]
    use_description = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        entity_name=entity_or_relation_name,
        description_list=use_description.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {entity_or_relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        logger.warning("entity description summary not found")
        summary = use_description
    return summary

# summarize the additional properties of the entity
async def _handle_entity_additional_properties(
    entity_name: str,
    additional_properties: str,
    global_config: dict,
) -> str:
    if global_config.get("skip_llm_summarization", False):
        return additional_properties
    use_llm_func: callable = global_config["llm_model_func"]
    llm_max_tokens = global_config["llm_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["entity_additional_properties_to_max_tokens"] # 可能需要修改 entity_properties_summary_to_max_tokens

    tokens = encode_string_by_tiktoken(additional_properties, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return additional_properties
    prompt_template = PROMPTS["summarize_entity_additional_properties"]
    use_additional_properties = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        entity_name=entity_name,
        additional_properties_list=use_additional_properties.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {entity_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        logger.warning("entity additional_properties summary not found")
        summary = use_additional_properties
    return summary

# summarize the descriptions of the relation
async def _handle_relation_summary(
    relation_name: str,
    description: str,
    global_config: dict,
) -> str:
    if global_config.get("skip_llm_summarization", False):
        return description
    use_llm_func: callable = global_config["llm_model_func"]
    llm_max_tokens = global_config["llm_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["relation_summary_to_max_tokens"]  # 可能需要修改  relation_summary_to_max_tokens

    tokens = encode_string_by_tiktoken(description, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return description
    prompt_template = PROMPTS["summarize_relation_descriptions"]
    use_description = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        relation_name=relation_name,
        relation_description_list=use_description.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        logger.warning("relation description summary not found")
        summary = use_description
    return summary

# summarize the keywords of the relation
async def _handle_relation_keywords_summary(
    relation_name: str,
    keywords: str,
    global_config: dict,
) -> str:
    if global_config.get("skip_llm_summarization", False):
        return keywords
    use_llm_func: callable = global_config["llm_model_func"]
    llm_max_tokens = global_config["llm_model_max_token_size"]
    tiktoken_model_name = global_config["tiktoken_model_name"]
    summary_max_tokens = global_config["relation_keywords_to_max_tokens"]  # 可能需要修改relation_keywords_summary_to_max_tokens

    tokens = encode_string_by_tiktoken(keywords, model_name=tiktoken_model_name)
    if len(tokens) < summary_max_tokens:  # No need for summary
        return keywords
    prompt_template = PROMPTS["summarize_relation_keywords"]
    use_keywords = decode_tokens_by_tiktoken(
        tokens[:llm_max_tokens], model_name=tiktoken_model_name
    )
    context_base = dict(
        relation_name=relation_name,
        keywords_list=use_keywords.split(GRAPH_FIELD_SEP),
    )
    use_prompt = prompt_template.format(**context_base)
    logger.debug(f"Trigger summary: {relation_name}")
    summary = await use_llm_func(use_prompt, max_tokens=summary_max_tokens)
    if summary is None:
        logger.warning("relation keywords summary not found")
        summary = use_keywords
    return summary

async def _handle_single_entity_extraction(
    record_attributes: list[str],
    chunk_key: str,
    global_config: dict | None = None,
):
    if len(record_attributes) < 4 or record_attributes[0] != '"Entity"' :
        return None
    # add this record as a node in the G
    entity_name = _canonicalize_extracted_entity_name(
        record_attributes[1], global_config
    )
    if not entity_name.strip():
        return None
    entity_type = clean_str(record_attributes[2].upper())
    if global_config and ontology_enabled(global_config):
        entity_type = global_config.get("ontology", {}).get(
            entity_name, {}
        ).get("type", entity_type).upper()
    entity_description = clean_str(record_attributes[3])
    entity_source_id = chunk_key
    entity_additional_properties = clean_str(record_attributes[4:])
    surface_name = clean_str(record_attributes[1])

    return dict(
        entity_name=entity_name,
        surface_mentions=[{"source_id": chunk_key, "surface": surface_name}],
        entity_type=entity_type,
        description=entity_description,
        source_id=entity_source_id,
        additional_properties=entity_additional_properties,
    )


async def _handle_single_relationship_extraction_low(
    record_attributes: list[str],
    chunk_key: str,
    global_config: dict | None = None,
):
    if len(record_attributes) < 6 or record_attributes[0] != '"Low-order Hyperedge"':
        return None
    # add this record as hyperedge
    entity_num = len(record_attributes) - 3
    entities = []
    for i in range(1, entity_num):
        entities.append(
            _canonicalize_extracted_entity_name(
                record_attributes[i], global_config
            )
        )
    edge_description = clean_str(record_attributes[-3])

    edge_keywords = clean_str(record_attributes[-2])
    edge_source_id = chunk_key
    if global_config and global_config.get("enforce_ontology_schema", False):
        validation = validate_hyperedge(
            entities,
            global_config.get("ontology", {}),
            global_config.get("ontology_schema", {}),
            primary=False,
        )
        if not validation["valid"]:
            logger.warning(
                "Rejected LLM pairwise relation from %s: %s",
                chunk_key,
                "; ".join(validation["reasons"]),
            )
            return None
    weight = (
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 0.75 # 如果无权重，则默认0.75
    )
    return dict(
        entityN=entities,
        weight=weight,
        description=edge_description,
        keywords=edge_keywords,
        source_id=edge_source_id,
        level_hg="Low-order Hyperedge",
        relation_origin="llm_extracted",
        is_auxiliary=False,
    )

async def _handle_single_relationship_extraction_high(
    record_attributes: list[str],
    chunk_key: str,
    global_config: dict | None = None,
):
    if len(record_attributes) < 7 or record_attributes[0] != '"High-order Hyperedge"':
        return None
    # add this record as hyperedge
    entity_num = len(record_attributes) - 4
    entities = []
    for i in range(1, entity_num):
        entities.append(
            _canonicalize_extracted_entity_name(
                record_attributes[i], global_config
            )
        )
    edge_description = clean_str(record_attributes[-4])
    edge_keywords = clean_str(record_attributes[-2])
    edge_source_id = chunk_key
    if global_config and global_config.get("enforce_ontology_schema", False):
        validation = validate_hyperedge(
            entities,
            global_config.get("ontology", {}),
            global_config.get("ontology_schema", {}),
            primary=True,
        )
        if not validation["valid"]:
            logger.warning(
                "Rejected LLM high-order hyperedge from %s: %s",
                chunk_key,
                "; ".join(validation["reasons"]),
            )
            return None
    weight = (
        float(record_attributes[-1]) if is_float_regex(record_attributes[-1]) else 0.75
    )
    return dict(
        entityN=entities,
        weight=weight,
        description=edge_description,
        keywords=edge_keywords,
        source_id=edge_source_id,
        level_hg="High-order Hyperedge",
        relation_origin="llm_extracted",
        is_auxiliary=False,
    )


async def _handle_single_typed_relation_extraction(
    record_attributes: list[str],
    chunk_key: str,
    global_config: dict | None = None,
):
    """Parse one schema-named directed relation and reject type/signature violations."""
    if len(record_attributes) < 7 or record_attributes[0] != '"Typed Relation"':
        return None

    relation_name = clean_str(record_attributes[1])
    source = _canonicalize_extracted_entity_name(record_attributes[2], global_config)
    target = _canonicalize_extracted_entity_name(record_attributes[3], global_config)
    description = clean_str(record_attributes[4])
    keywords = clean_str(record_attributes[5])
    weight = float(record_attributes[6]) if is_float_regex(record_attributes[6]) else 0.75
    assertion = {"relation": relation_name, "source": source, "target": target}

    if global_config and global_config.get("enforce_ontology_schema", False):
        validation = validate_hyperedge(
            {"entity_set": [source, target], "relation_assertions": [assertion]},
            global_config.get("ontology", {}),
            global_config.get("ontology_schema", {}),
            primary=False,
        )
        if not validation["valid"]:
            logger.warning(
                "Rejected typed relation from %s: %s",
                chunk_key,
                "; ".join(validation["reasons"]),
            )
            return None

    return {
        "entityN": [source, target],
        "weight": weight,
        "description": description,
        "keywords": keywords,
        "source_id": chunk_key,
        "level_hg": "Typed Pairwise Relation",
        "relation_origin": "llm_typed_relation",
        "relation_assertions": [assertion],
        "is_auxiliary": False,
    }


async def _merge_nodes_then_upsert(
    entity_name: str,
    nodes_data: list[dict],
    knowledge_hypergraph_inst,
    global_config: dict,
):
    already_entity_types = []
    already_source_ids = []
    already_description = []
    already_additional_properties = []
    already_surface_mentions = []

    already_node = await knowledge_hypergraph_inst.get_vertex(entity_name)
    if already_node is not None:
        already_entity_types.append(already_node["entity_type"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_node["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_node["description"])
        already_additional_properties.append(already_node["additional_properties"])
        already_surface_mentions.extend(already_node.get("surface_mentions", []) or [])

    entity_type = sorted(
        Counter(
            [dp["entity_type"] for dp in nodes_data] + already_entity_types
        ).items(),
        key=lambda x: x[1],
        reverse=True,
    )[0][0]

    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in nodes_data] + already_description))
    )
    additional_properties = GRAPH_FIELD_SEP.join(
        sorted(set(
            prop
            for dp in nodes_data
            for prop in dp["additional_properties"]
        ) | set(already_additional_properties))
    )
    source_id = GRAPH_FIELD_SEP.join(
        sorted(set([dp["source_id"] for dp in nodes_data] + already_source_ids))
    )
    surface_candidates = [
        mention
        for dp in nodes_data
        for mention in (dp.get("surface_mentions", []) or [])
    ] + already_surface_mentions
    surface_mentions_by_key = {}
    for mention in surface_candidates:
        if not isinstance(mention, dict):
            continue
        key = (str(mention.get("source_id", "")), str(mention.get("surface", "")))
        surface_mentions_by_key[key] = {"source_id": key[0], "surface": key[1]}
    surface_mentions = [
        surface_mentions_by_key[key] for key in sorted(surface_mentions_by_key)
    ]
    description = await _handle_entity_summary(
        entity_name, description, global_config
    )
    additional_properties = await _handle_entity_additional_properties(  # 应该新建一个合并附属信息的函数，以及prompt
        entity_name, additional_properties, global_config
    )
    node_data = dict(
        entity_type=entity_type,
        description=description,
        source_id=source_id,
        additional_properties=additional_properties,
        surface_mentions=surface_mentions,
    )
    await knowledge_hypergraph_inst.upsert_vertex(
        entity_name,
        node_data,
    )
    node_data["entity_name"] = entity_name
    return node_data


async def _merge_edges_then_upsert(
    id_set: tuple,
    edges_data: list[dict],
    knowledge_hypergraph_inst,
    global_config: dict,
):
    already_weights = []
    already_source_ids = []
    already_description = []
    already_keywords = []
    already_origins = []
    already_auxiliary_flags = []
    already_relation_assertions = []
    already_temporal_observations = []

    if await knowledge_hypergraph_inst.has_hyperedge(id_set):
        already_edge = await knowledge_hypergraph_inst.get_hyperedge(id_set)
        already_weights.append(already_edge["weight"])
        already_source_ids.extend(
            split_string_by_multi_markers(already_edge["source_id"], [GRAPH_FIELD_SEP])
        )
        already_description.append(already_edge["description"])
        already_keywords.extend(
            split_string_by_multi_markers(already_edge["keywords"], [GRAPH_FIELD_SEP])
        )
        already_origins.extend(already_edge.get("relation_origins", []))
        already_auxiliary_flags.append(bool(already_edge.get("is_auxiliary", False)))
        already_relation_assertions.extend(
            already_edge.get("relation_assertions", []) or []
        )
        already_temporal_observations.extend(
            already_edge.get("temporal_observations", []) or []
        )

    weight = sum([dp["weight"] for dp in edges_data] + already_weights)
    description = GRAPH_FIELD_SEP.join(
        sorted(set([dp["description"] for dp in edges_data] + already_description))
    )
    keywords = GRAPH_FIELD_SEP.join(
        sorted(set([dp["keywords"] for dp in edges_data] + already_keywords))
    )
    source_id = GRAPH_FIELD_SEP.join(
        sorted(set([dp["source_id"] for dp in edges_data] + already_source_ids))
    )
    relation_origins = sorted(
        set(
            [dp.get("relation_origin", "unknown") for dp in edges_data]
            + already_origins
        )
    )
    auxiliary_flags = [
        bool(dp.get("is_auxiliary", False)) for dp in edges_data
    ] + already_auxiliary_flags
    is_auxiliary = bool(auxiliary_flags) and all(auxiliary_flags)
    assertion_candidates = [
        assertion
        for dp in edges_data
        for assertion in (dp.get("relation_assertions", []) or [])
    ] + already_relation_assertions
    relation_assertions_by_key = {}
    for assertion in assertion_candidates:
        try:
            assertion_key = json.dumps(assertion, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            assertion_key = str(assertion)
        relation_assertions_by_key[assertion_key] = assertion
    relation_assertions = [
        relation_assertions_by_key[key] for key in sorted(relation_assertions_by_key)
    ]
    temporal_candidates = [
        observation
        for dp in edges_data
        for observation in (dp.get("temporal_observations", []) or [])
    ] + already_temporal_observations
    temporal_observations_by_key = {}
    for observation in temporal_candidates:
        try:
            observation_key = json.dumps(
                observation, sort_keys=True, ensure_ascii=False
            )
        except (TypeError, ValueError):
            observation_key = str(observation)
        temporal_observations_by_key[observation_key] = observation
    temporal_observations = [
        temporal_observations_by_key[key]
        for key in sorted(temporal_observations_by_key)
    ]
    arity = len(id_set)
    relation_level = "high_order" if arity >= 3 else "pairwise"

    for need_insert_id in id_set:
        if not (await knowledge_hypergraph_inst.has_vertex(need_insert_id)):
            await knowledge_hypergraph_inst.upsert_vertex(
                need_insert_id,
                {
                    "source_id": source_id,
                    "description": "UNKNOWN", # 超边描述
                    "additional_properties": "UNKNOWN", # 超边关键词
                    "entity_type": "UNKNOWN",
                },
            )
    description = await _handle_relation_summary(  # 应该重新写一个针对超边描述进行合并的函数
        id_set, description, global_config
    )

    filter_keywords = await _handle_relation_keywords_summary(  # 应该重新写一个针对超边的关键词进行合并的函数
        id_set, keywords, global_config
    )

    await knowledge_hypergraph_inst.upsert_hyperedge(
        id_set,
        dict(
            description=description,
            keywords=filter_keywords,
            source_id=source_id,
            weight=weight,
            arity=arity,
            relation_level=relation_level,
            relation_origins=relation_origins,
            is_auxiliary=is_auxiliary,
            relation_assertions=relation_assertions,
            temporal_observations=temporal_observations,
        ),
    )

    edge_data = dict(
        id_set=id_set,
        description=description,
        keywords=filter_keywords,
        source_id=source_id,
        weight=weight,
        arity=arity,
        relation_level=relation_level,
        relation_origins=relation_origins,
        is_auxiliary=is_auxiliary,
        relation_assertions=relation_assertions,
        temporal_observations=temporal_observations,
    )

    return edge_data


async def extract_entities(
    chunks: dict[str, TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entity_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    global_config: dict,
) -> Union[BaseHypergraphStorage, None]:
    use_llm_func: callable = global_config["llm_model_func"]
    entity_extract_max_gleaning = global_config["entity_extract_max_gleaning"]

    ordered_chunks = list(chunks.items())

    entity_extract_prompt = PROMPTS["entity_extraction"]
    example_base = dict(
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"]
    )
    if ontology_enabled(global_config):
        example_str = _build_compact_ontology_example(global_config, example_base)
    else:
        example_str = PROMPTS["entity_extraction_compact_generic_example"].format(**example_base)

    extraction_entity_types = list(PROMPTS["DEFAULT_ENTITY_TYPES"])
    for domain_type in [
        "service",
        "constraint",
        "resource",
        "metric",
        "state",
        "action",
    ]:
        if domain_type not in {item.lower() for item in extraction_entity_types}:
            extraction_entity_types.append(domain_type)
    if ontology_enabled(global_config):
        extraction_entity_types = _unique_preserve_order(
            [
                info.get("type", "concept")
                for info in global_config.get("ontology", {}).values()
            ]
            + extraction_entity_types
        )
    context_base = dict(
        language=PROMPTS["DEFAULT_LANGUAGE"],
        entity_types=",".join(extraction_entity_types),
        tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        record_delimiter=PROMPTS["DEFAULT_RECORD_DELIMITER"],
        completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        examples = example_str
    )
    continue_prompt = PROMPTS["entity_continue_extraction"]
    if_loop_prompt = PROMPTS["entity_if_loop_extraction"]

    async def _process_single_content(chunk_key_dp: tuple[str, TextChunkSchema]):
        chunk_key = chunk_key_dp[0]
        chunk_dp = chunk_key_dp[1]
        content = chunk_dp["content"]
        maybe_nodes = defaultdict(list)
        maybe_edges = defaultdict(list)
        maybe_edges_low = defaultdict(list)
        maybe_edges_high = defaultdict(list)

        (
            ontology_nodes,
            ontology_edges,
            ontology_edges_low,
            ontology_edges_high,
            has_ontology_facts,
        ) = _extract_ontology_facts_from_chunk(chunk_dp, chunk_key, global_config)

        for store, source in [
            (maybe_nodes, ontology_nodes),
            (maybe_edges, ontology_edges),
            (maybe_edges_low, ontology_edges_low),
            (maybe_edges_high, ontology_edges_high),
        ]:
            for key, values in source.items():
                store[key].extend(values)

        fact_mode = global_config.get("ontology_fact_source_mode", "llm")
        # Annotation mode is a closed, no-LLM construction path.  A source with
        # no curated ontology facts remains available in the text index only;
        # it must not silently trigger model extraction.
        should_run_llm_extraction = fact_mode != "annotations"

        if should_run_llm_extraction:
            hint_prompt = entity_extract_prompt.format(
                **context_base,
                ontology_guidance=_build_ontology_extraction_guidance(
                    global_config, content
                ),
                input_text=content,
            )

            final_result = await use_llm_func(hint_prompt)
            if final_result is None and not has_ontology_facts:
                return None,None,None,None

            if final_result is not None:
                history = pack_user_ass_to_openai_messages(hint_prompt, final_result)
                for now_glean_index in range(entity_extract_max_gleaning):
                    glean_result = await use_llm_func(continue_prompt, history_messages=history)
                    if glean_result is None:
                        break

                    history += pack_user_ass_to_openai_messages(continue_prompt, glean_result)
                    final_result += glean_result
                    if now_glean_index == entity_extract_max_gleaning - 1:
                        break

                    if_loop_result: str = await use_llm_func(
                        if_loop_prompt, history_messages=history
                    )
                    if_loop_result = if_loop_result.strip().strip('"').strip("'").lower()
                    if if_loop_result != "yes":
                        break

                records = split_string_by_multi_markers(
                    final_result,
                    [context_base["record_delimiter"], context_base["completion_delimiter"]],
                )

                for record in records:
                    record = re.search(r"\((.*)\)", record)
                    if record is None:
                        continue
                    record = record.group(1)
                    record_attributes = split_string_by_multi_markers(
                        record, [context_base["tuple_delimiter"]]
                    )
                    if_entities = await _handle_single_entity_extraction(
                        record_attributes, chunk_key, global_config
                    )
                    if if_entities is not None:
                        maybe_nodes[if_entities["entity_name"]].append(if_entities)
                        continue

                    if_typed_relation = await _handle_single_typed_relation_extraction(
                        record_attributes, chunk_key, global_config
                    )
                    if if_typed_relation is not None:
                        relation_key = tuple(if_typed_relation["entityN"])
                        maybe_edges[relation_key].append(if_typed_relation)
                        maybe_edges_low[relation_key].append(if_typed_relation)
                        continue

                    if_relation = await _handle_single_relationship_extraction_low(
                        record_attributes, chunk_key, global_config
                    )
                    if if_relation is not None:
                        maybe_edges[tuple((if_relation["entityN"]))].append(
                            if_relation
                        )
                        maybe_edges_low[tuple((if_relation["entityN"]))].append(
                            if_relation
                        )

                    if_relation = await _handle_single_relationship_extraction_high(
                        record_attributes, chunk_key, global_config
                    )
                    if if_relation is not None:
                        maybe_edges[tuple((if_relation["entityN"]))].append(
                            if_relation
                        )
                        maybe_edges_high[tuple((if_relation["entityN"]))].append(
                            if_relation
                        )

        if global_config.get("paper_retrieval", False):
            # Keep only primary factual blocks. Preserve typed assertions emitted
            # for the same source chunk when both endpoints belong to a block.
            minimum_arity = global_config["ontology_schema"]["hyperedge_rules"]["min_primary_arity"]
            typed_assertions = [
                assertion
                for records in maybe_edges_low.values()
                for record in records
                for assertion in record.get("relation_assertions", [])
            ]
            ontology = global_config["ontology"]
            primary_edges = defaultdict(list)
            for edge_records in maybe_edges.values():
                for record in edge_records:
                    members = tuple(sorted(set(record["entityN"])))
                    if len(members) < minimum_arity or record.get("is_auxiliary"):
                        continue
                    assertions = record.get("relation_assertions", []) + [
                        assertion for assertion in typed_assertions
                        if assertion["source"] in members and assertion["target"] in members
                    ]
                    primary_edges[members].append(
                        {**record, "entityN": list(members), "relation_assertions": assertions}
                    )
                    for member in members:
                        if member not in maybe_nodes:
                            maybe_nodes[member].append({
                                "entity_name": member,
                                "entity_type": ontology[member]["type"].upper(),
                                "description": build_concept_description(member, ontology),
                                "source_id": chunk_key,
                                "additional_properties": [],
                            })
            maybe_edges = primary_edges
            maybe_edges_low = {}
            maybe_edges_high = primary_edges
            maybe_nodes = {name: records for name, records in maybe_nodes.items() if name in ontology}

        return dict(maybe_nodes), dict(maybe_edges), dict(maybe_edges_low), dict(maybe_edges_high)

    # use_llm_func is wrapped in ascynio.Semaphore, limiting max_async callings
    results = await asyncio.gather(
        *[_process_single_content(c) for c in ordered_chunks ]
    )

    maybe_nodes = defaultdict(list)
    maybe_edges = defaultdict(list)
    high = defaultdict(list)
    low = defaultdict(list)
    for m_nodes, m_edges, low_edge, high_edge in results:
        if m_nodes is not None:
            for k, v in m_nodes.items():
                maybe_nodes[k].extend(v)
        if m_edges is not None:
            for k, v in m_edges.items():
                maybe_edges[tuple(sorted(k))].extend(v)
        if low_edge is not None:
            for k, v in low_edge.items():
                low[tuple(sorted(k))].extend(v)
        if high_edge is not None:
            for k, v in high_edge.items():
                high[tuple(sorted(k))].extend(v)
        if m_nodes is None or m_edges is None or low_edge is None or high_edge is None:
            logger.warning("Empty extraction result")
    """
        update the hypergraph database
    """
    all_entities_data = await asyncio.gather(
        *[
            _merge_nodes_then_upsert(k, v, knowledge_hypergraph_inst, global_config)
            for k, v in maybe_nodes.items()
        ]
    )

    all_relationships_data = await asyncio.gather(
        *[
            _merge_edges_then_upsert(k, v, knowledge_hypergraph_inst, global_config)
            for k, v in maybe_edges.items()
        ]
    )
    if not len(all_entities_data):
        logger.warning("Didn't extract any entities, maybe your LLM is not working")
        return None
    if not len(all_relationships_data):
        logger.warning(
            "Didn't extract any relationships, maybe your LLM is not working"
        )
        return None

    if entity_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                "content": dp["entity_name"] + dp["description"],
                "entity_name": dp["entity_name"],
                "entity_type": dp.get("entity_type"),
                "source_id": dp.get("source_id", ""),
                "surface_mentions": dp.get("surface_mentions", []),
            }
            for dp in all_entities_data
        }
        await entity_vdb.upsert(data_for_vdb)

    if relationships_vdb is not None:
        data_for_vdb = {
            compute_mdhash_id(str(sorted(dp["id_set"])), prefix="rel-"): {
                "id_set": dp["id_set"],
                "arity": dp.get("arity", len(dp["id_set"])),
                "relation_level": dp.get("relation_level", "high_order" if len(dp["id_set"]) >= 3 else "pairwise"),
                "is_auxiliary": dp.get("is_auxiliary", False),
                "relation_assertions": dp.get("relation_assertions", []),
                "temporal_observations": dp.get("temporal_observations", []),
                "relation_origins": dp.get("relation_origins", []),
                "source_id": dp.get("source_id", ""),
                "content": dp.get("relation_level", "relation")
                           + " "
                           + dp["keywords"]
                           + str(dp["id_set"])
                           + json.dumps(dp.get("relation_assertions", []), ensure_ascii=False)
                           + json.dumps(dp.get("temporal_observations", []), ensure_ascii=False)
                           + dp["description"],
            }
            for dp in all_relationships_data
        }
        await relationships_vdb.upsert(data_for_vdb)

    return knowledge_hypergraph_inst


async def _build_entity_query_context(
    query,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict | None = None,
):
    paper_retrieval = (global_config or {}).get("paper_retrieval", False)
    results = await entities_vdb.query(
        query, top_k=query_param.top_k if paper_retrieval else query_param.top_k * 4
    )
    results = sorted(
        results,
        key=lambda item: (
            float(item.get("distance", float("inf"))),
            str(item.get("entity_name", "")),
        ),
    )
    if global_config and ontology_enabled(global_config) and (
        not paper_retrieval or global_config.get("policy_aware_retrieval")
    ):
        ontology = global_config.get("ontology", {})
        seeded_results = []
        for concept in extract_ontology_concepts(query, ontology):
            if paper_retrieval and ontology[concept].get("type") != "service":
                continue
            if await knowledge_hypergraph_inst.has_vertex(concept):
                seeded_results.append(
                    {
                        "entity_name": concept,
                        "distance": -1.0,
                        "retrieval_source": "ontology_exact",
                    }
                )
        seeded_names = {item["entity_name"] for item in seeded_results}
        results = seeded_results + [
            item for item in results if item.get("entity_name") not in seeded_names
        ]
        results = results[: query_param.top_k]
    if not len(results):
        return None
    node_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(r["entity_name"]) for r in results]
    )

    if not all([n is not None for n in node_datas]):
        logger.warning("Some nodes are missing, maybe the storage is damaged")
    node_degrees = await asyncio.gather(
        *[knowledge_hypergraph_inst.vertex_degree(r["entity_name"]) for r in results]
    )

    node_datas = [
        {
            **n,
            "entity_name": k["entity_name"],
            "rank": d,
            "retrieval_distance": (
                float(k["distance"]) if k.get("distance") is not None else None
            ),
        }
        for k, n, d in zip(results, node_datas, node_degrees)
        if n is not None
    ]

    use_text_units = await _find_most_related_text_unit_from_entities(
        node_datas, query_param, text_chunks_db, knowledge_hypergraph_inst
    )

    use_relations = await _find_most_related_edges_from_entities(
        node_datas, query_param, knowledge_hypergraph_inst, preserve_seed_order=paper_retrieval
    )

    if paper_retrieval:
        incident_sources = await _find_related_text_unit_from_relationships(
            use_relations, query_param, text_chunks_db, knowledge_hypergraph_inst
        )
        use_text_units = _merge_retrieval_items(use_text_units + incident_sources, "chunk_id")

    logger.info(
        f"entity query uses {len(node_datas)} entites, {len(use_relations)} relations, {len(use_text_units)} text units"
    )
    entities_section_list = [["id", "entity", "type", "description", "additional properties", "rank"]]
    for i, n in enumerate(node_datas):
        entities_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n.get("additional_properties", "UNKNOWN"),
                n["rank"],
            ]
        )

    entities_context = list_of_list_to_csv(entities_section_list)

    relations_section_list = [[
        "id", "entity set", "description", "keywords", "weight", "rank",
        "temporal observations",
    ]]
    for i, e in enumerate(use_relations):
        relations_section_list.append(
            [
                i,
                e["src_tgt"],
                e["description"],
                e["keywords"],
                e["weight"],
                e["rank"],
                json.dumps(e.get("temporal_observations", []), ensure_ascii=False),
            ]
        )

    relations_context = list_of_list_to_csv(relations_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    context_string = f"""
-----Entities-----
```csv
{entities_context}
```
-----Relationships-----
```csv
{relations_context}
```
-----Sources-----
```csv
{text_units_context}
```
"""

    # 返回包含上下文字符串和结构化数据的字典
    return {
        "context": context_string,
        "entities": [
            {
                "id": i,
                "entity_name": n["entity_name"],
                "entity_type": n.get("entity_type", "UNKNOWN"),
                "description": n.get("description", "UNKNOWN"),
                "additional_properties": n.get("additional_properties", "UNKNOWN"),
                "rank": n["rank"],
                "retrieval_distance": n.get("retrieval_distance"),
            }
            for i, n in enumerate(node_datas)
        ],
        "hyperedges": [
            {
                "id": i,
                "entity_set": _serialize_entity_set(e["src_tgt"]),
                "description": e["description"],
                "keywords": e["keywords"],
                "weight": e["weight"],
                "rank": e["rank"],
                "arity": e.get("arity", len(e["src_tgt"])),
                "relation_level": e.get("relation_level", "high_order" if len(e["src_tgt"]) >= 3 else "pairwise"),
                "relation_origins": e.get("relation_origins", []),
                "is_auxiliary": e.get("is_auxiliary", False),
                "relation_assertions": e.get("relation_assertions", []),
                "temporal_observations": e.get("temporal_observations", []),
                "source_chunk_ids": split_string_by_multi_markers(e.get("source_id", ""), [GRAPH_FIELD_SEP]),
            }
            for i, e in enumerate(use_relations)
        ],
        "text_units": [
            _serialize_text_unit(t, i) for i, t in enumerate(use_text_units)
        ]
    }


async def _find_most_related_text_unit_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in node_datas
    ]

    edges = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_nbr_e_of_vertex(dp['entity_name']) for dp in node_datas]
    )

    all_one_hop_nodes = set()
    for this_edges in edges:
        if not this_edges:
            continue
        for edge_tuple in this_edges:
            all_one_hop_nodes.update(edge_tuple)

    all_one_hop_nodes = sorted(all_one_hop_nodes)
    all_one_hop_nodes_data = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(e) for e in all_one_hop_nodes]
    )

    # Add null check for node data
    all_one_hop_text_units_lookup = {
        k: set(split_string_by_multi_markers(v["source_id"], [GRAPH_FIELD_SEP]))
        for k, v in zip(all_one_hop_nodes, all_one_hop_nodes_data)
        if v is not None and "source_id" in v  # Add source_id check
    }

    all_text_units_lookup = {}
    for index, (this_text_units, this_edges) in enumerate(zip(text_units, edges)):
        for c_id in this_text_units:
            if c_id in all_text_units_lookup:
                continue
            relation_counts = 0
            if this_edges:  # Add check for None edges
                for edge_tuple in this_edges:
                    for e in edge_tuple:
                        if (
                            e in all_one_hop_text_units_lookup
                            and c_id in all_one_hop_text_units_lookup[e]
                        ):
                            relation_counts += 1

            chunk_data = await text_chunks_db.get_by_id(c_id)
            if chunk_data is not None and "content" in chunk_data:  # Add content check
                all_text_units_lookup[c_id] = {
                    "data": chunk_data,
                    "order": index,
                    "relation_counts": relation_counts,
                }

    # Filter out None values and ensure data has content
    all_text_units = [
        {"id": k, **v}
        for k, v in all_text_units_lookup.items()
        if v is not None and v.get("data") is not None and "content" in v["data"]
    ]

    if not all_text_units:
        logger.warning("No valid text units found")
        return []

    all_text_units = sorted(
        all_text_units,
        key=lambda x: (x["order"], -x["relation_counts"])
    )

    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )

    all_text_units = [
        {
            "chunk_id": t["id"],
            **t["data"],
        }
        for t in all_text_units
    ]
    return all_text_units


async def _find_most_related_edges_from_entities(
    node_datas: list[dict],
    query_param: QueryParam,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    preserve_seed_order: bool = False,
):
    all_related_edges = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_nbr_e_of_vertex(dp['entity_name']) for dp in node_datas]
    )

    edges_by_seed = [
        sorted({tuple(sorted(edge)) for edge in (edges or [])})
        for edges in all_related_edges
    ]
    all_edges = list(dict.fromkeys(edge for edges in edges_by_seed for edge in edges))
    if not preserve_seed_order:
        all_edges.sort()
    all_edges_pack = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_hyperedge(e) for e in all_edges]
    )

    all_edges_degree = await asyncio.gather(
        *[knowledge_hypergraph_inst.hyperedge_degree(e) for e in all_edges]
    )
    all_edges_data = [
        {"src_tgt": k, "rank": d, **v}
        for k, v, d in zip(all_edges, all_edges_pack, all_edges_degree)
        if v
    ]

    if preserve_seed_order:
        return all_edges_data
    all_edges_data = sorted(
        all_edges_data,
        key=lambda x: (
            -int(_is_primary_high_order_edge(x)),
            -_hyperedge_arity(x),
            -(x.get("rank", 0) or 0),
            -(x.get("weight", 0) or 0),
            tuple(x.get("src_tgt", [])),
        ),
    )
    all_edges_data = truncate_list_by_token_size(
        all_edges_data,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_relation_context,
    )
    return all_edges_data


async def _build_relation_query_context(
    keywords,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict | None = None,
):
    paper_retrieval = (global_config or {}).get("paper_retrieval", False)
    candidate_top_k = query_param.top_k if paper_retrieval else query_param.top_k * 4
    results = await relationships_vdb.query(
        keywords, top_k=candidate_top_k
    )
    results = sorted(
        results,
        key=lambda item: (
            float(item.get("distance", float("inf"))),
            tuple(item.get("id_set", [])),
        ),
    )

    if global_config and ontology_enabled(global_config) and not paper_retrieval:
        ontology = global_config.get("ontology", {})
        query_concepts = set(extract_ontology_concepts(keywords, ontology))
        seeded_edges = set()
        for concept in query_concepts:
            if await knowledge_hypergraph_inst.has_vertex(concept):
                for edge in await knowledge_hypergraph_inst.get_nbr_e_of_vertex(concept):
                    seeded_edges.add(tuple(sorted(edge)))

        seeded_results = []
        for edge in seeded_edges:
            overlap = len(query_concepts & set(edge))
            if overlap == 0:
                continue
            high_order_bonus = min(len(edge), 8) / 100.0
            seeded_results.append(
                {
                    "id_set": edge,
                    "distance": float(-overlap - high_order_bonus),
                    "retrieval_source": "ontology_exact",
                }
            )
        seeded_results.sort(
            key=lambda item: (item["distance"], tuple(item["id_set"]))
        )
        seeded_keys = {tuple(sorted(item["id_set"])) for item in seeded_results}
        results = seeded_results + [
            item
            for item in results
            if tuple(sorted(item.get("id_set", []))) not in seeded_keys
        ]
        results = results[:candidate_top_k]

    if not len(results):
        return None

    edge_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_hyperedge(r['id_set']) for r in results]
    )

    if not all([n is not None for n in edge_datas]):
        logger.warning("Some edges are missing, maybe the storage is damaged")
    edge_degree = await asyncio.gather(
        *[knowledge_hypergraph_inst.hyperedge_degree(e['id_set']) for e in results]
    )

    edge_datas = [
        {
            "id_set": k["id_set"],
            "rank": d,
            "retrieval_distance": (
                float(k["distance"]) if k.get("distance") is not None else None
            ),
            **v,
        }
        for k, v, d in zip(results, edge_datas, edge_degree)
        if v is not None
    ]
    if not paper_retrieval:
        edge_datas.sort(
            key=lambda x: (
                x.get("retrieval_distance")
                if x.get("retrieval_distance") is not None
                else float("inf"),
                -int(_is_primary_high_order_edge(x)),
                -_hyperedge_arity(x),
                -(x.get("weight", 0) or 0),
                -(x.get("rank", 0) or 0),
                tuple(x.get("id_set", [])),
            )
        )
        edge_datas = _select_hyperedge_mix(
            edge_datas,
            query_param.top_k,
            (global_config or {}).get("retrieval_high_order_ratio", 0.7),
        )
        edge_datas = truncate_list_by_token_size(
            edge_datas,
            key=lambda x: x["description"],
            max_token_size=query_param.max_token_for_relation_context,
        )

    use_entities = await _find_most_related_entities_from_relationships(
        edge_datas, query_param, knowledge_hypergraph_inst
    )
    use_text_units = await _find_related_text_unit_from_relationships(
        edge_datas, query_param, text_chunks_db, knowledge_hypergraph_inst
    )
    logger.info(
        f"relation query uses {len(use_entities)} entites, {len(edge_datas)} relations, {len(use_text_units)} text units"
    )
    relations_section_list = [
        ["id", "entity set", "description", "keywords", "weight", "rank"]
    ]
    for i, e in enumerate(edge_datas):
        relations_section_list.append(
            [
                i,
                e["id_set"],
                e["description"],
                e["keywords"],
                e["weight"],
                e["rank"],
            ]
        )
    relations_context = list_of_list_to_csv(relations_section_list)

    entites_section_list = [["id", "entity", "type", "description", "additional properties", "rank"]]
    for i, n in enumerate(use_entities):
        entites_section_list.append(
            [
                i,
                n["entity_name"],
                n.get("entity_type", "UNKNOWN"),
                n.get("description", "UNKNOWN"),
                n.get("additional properties", "UNKNOWN"),
                n["rank"],
            ]
        )
    entities_context = list_of_list_to_csv(entites_section_list)

    text_units_section_list = [["id", "content"]]
    for i, t in enumerate(use_text_units):
        text_units_section_list.append([i, t["content"]])
    text_units_context = list_of_list_to_csv(text_units_section_list)

    context_string = f"""
-----Entities-----
```csv
{entities_context}
```
-----Relationships-----
```csv
{relations_context}
```
-----Sources-----
```csv
{text_units_context}
```
"""

    # 返回包含上下文字符串和结构化数据的字典
    return {
        "context": context_string,
        "entities": [
            {
                "id": i,
                "entity_name": n["entity_name"],
                "entity_type": n.get("entity_type", "UNKNOWN"),
                "description": n.get("description", "UNKNOWN"),
                "additional_properties": n.get("additional properties", "UNKNOWN"),
                "rank": n["rank"]
            }
            for i, n in enumerate(use_entities)
        ],
        "hyperedges": [
            {
                "id": i,
                "entity_set": _serialize_entity_set(e["id_set"]),
                "description": e["description"],
                "keywords": e["keywords"],
                "weight": e["weight"],
                "rank": e["rank"],
                "retrieval_distance": e.get("retrieval_distance"),
                "arity": e.get("arity", len(e["id_set"])),
                "relation_level": e.get("relation_level", "high_order" if len(e["id_set"]) >= 3 else "pairwise"),
                "relation_origins": e.get("relation_origins", []),
                "is_auxiliary": e.get("is_auxiliary", False),
                "relation_assertions": e.get("relation_assertions", []),
                "temporal_observations": e.get("temporal_observations", []),
                "source_chunk_ids": split_string_by_multi_markers(e.get("source_id", ""), [GRAPH_FIELD_SEP]),
            }
            for i, e in enumerate(edge_datas)
        ],
        "text_units": [
            _serialize_text_unit(t, i) for i, t in enumerate(use_text_units)
        ]
    }

async def _find_most_related_entities_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    entity_names = set()
    for e in edge_datas:
        for f in e["id_set"]:
            if await knowledge_hypergraph_inst.has_vertex(f):
                entity_names.add(f)

    entity_names = sorted(entity_names)

    node_datas = await asyncio.gather(
        *[knowledge_hypergraph_inst.get_vertex(entity_name) for entity_name in entity_names]
    )

    node_degrees = await asyncio.gather(
        *[knowledge_hypergraph_inst.vertex_degree(entity_name) for entity_name in entity_names]
    )

    node_datas = [
        {**n, "entity_name": k, "rank": d}
        for k, n, d in zip(entity_names, node_datas, node_degrees)
    ]

    node_datas = truncate_list_by_token_size(
        node_datas,
        key=lambda x: x["description"],
        max_token_size=query_param.max_token_for_entity_context,
    )

    return node_datas


async def _find_related_text_unit_from_relationships(
    edge_datas: list[dict],
    query_param: QueryParam,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    knowledge_hypergraph_inst: BaseHypergraphStorage,
):
    text_units = [
        split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
        for dp in edge_datas
    ]

    all_text_units_lookup = {}

    for index, unit_list in enumerate(text_units):
        for c_id in unit_list:
            if c_id not in all_text_units_lookup:
                all_text_units_lookup[c_id] = {
                    "data": await text_chunks_db.get_by_id(c_id),
                    "order": index,
                }

    if any([v is None for v in all_text_units_lookup.values()]):
        logger.warning("Text chunks are missing, maybe the storage is damaged")
    all_text_units = [
        {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None
    ]
    all_text_units = sorted(all_text_units, key=lambda x: x["order"])
    all_text_units = truncate_list_by_token_size(
        all_text_units,
        key=lambda x: x["data"]["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )
    all_text_units: list[TextChunkSchema] = [
        {
            "chunk_id": t["id"],
            **t["data"],
        }
        for t in all_text_units
    ]

    return all_text_units


async def hyper_query(
    query,
    knowledge_hypergraph_inst: BaseHypergraphStorage,
    entities_vdb: BaseVectorStorage,
    relationships_vdb: BaseVectorStorage,
    text_chunks_db: BaseKVStorage[TextChunkSchema],
    query_param: QueryParam,
    global_config: dict,
):
    entity_context = None
    relation_context = None
    keywords = global_config.get("baseline_keywords")
    entity_keywords, relation_keywords = keywords or _extract_rule_based_query_keywords(
        query, global_config, include_relations=True
    )
    retrieve_nodes, retrieve_edges = bool(entity_keywords), bool(relation_keywords)
    if retrieve_nodes and retrieve_edges:
        entity_context, relation_context = await asyncio.gather(
            _build_entity_query_context(
                entity_keywords,
                knowledge_hypergraph_inst,
                entities_vdb,
                text_chunks_db,
                query_param,
                global_config,
            ),
            _build_relation_query_context(
                relation_keywords,
                knowledge_hypergraph_inst,
                entities_vdb,
                relationships_vdb,
                text_chunks_db,
                query_param,
                global_config,
            ),
        )
    elif retrieve_nodes:
        """
        low_level_context: Retrieves vertices and their first-order neighbor hyperedges.
        high_level_context: Retrieves hyperedges and their first-order neighbor vertices.
        """
        entity_context = await _build_entity_query_context(
            entity_keywords,
            knowledge_hypergraph_inst,
            entities_vdb,
            text_chunks_db,
            query_param,
            global_config,
        )

    elif retrieve_edges:
        relation_context = await _build_relation_query_context(
            relation_keywords,
            knowledge_hypergraph_inst,
            entities_vdb,
            relationships_vdb,
            text_chunks_db,
            query_param,
            global_config,
        )
    context_json = merge_channel_contexts(entity_context, relation_context, global_config)
    return _apply_retrieval_budget_and_rerank(query, context_json, global_config)


def merge_channel_contexts(entity_context, relation_context, global_config):
    """Merge edge-first with distinct IDs and retain channel provenance."""
    entity_items = _merge_retrieval_items(
        _with_retrieval_channel((relation_context or {}).get("entities", []), "edge")
        + _with_retrieval_channel((entity_context or {}).get("entities", []), "node"),
        "entity_name",
    )
    hyperedge_items = _merge_retrieval_items(
        _with_retrieval_channel((relation_context or {}).get("hyperedges", []), "edge")
        + _with_retrieval_channel((entity_context or {}).get("hyperedges", []), "node"),
        "entity_set",
    )
    text_unit_items = _merge_retrieval_items(
        _with_retrieval_channel((relation_context or {}).get("text_units", []), "edge")
        + _with_retrieval_channel((entity_context or {}).get("text_units", []), "node"),
        "storage_chunk_id" if global_config.get("paper_retrieval") else "chunk_id",
    )
    context_json = {
        "entities": deduplicate_by_key(
            entity_items, "entity_name"
        ),
        "hyperedges": deduplicate_by_key(
            hyperedge_items, "entity_set"
        ),
        "text_units": text_unit_items,
    }
    return context_json


def ontology_enabled(global_config: dict) -> bool:
    return bool(global_config.get("ontology_enabled", False) and global_config.get("ontology"))


def apply_ontology_to_keywords(keywords: str, global_config: dict) -> str:
    if ontology_enabled(global_config):
        return enrich_keywords_with_ontology(keywords, global_config["ontology"])
    return keywords
