"""Retrieve, rerank and ground evidence before generating an intent frame."""

import json
import re

from .base import QueryParam
from .ontology import extract_ontology_concepts
from .operate import query_concept_groups
from .policy_retrieval import explicit_services, missing_joint_services, query_hints
from .refinement import refine_translation
from .utils import compute_mdhash_id
from .vocabulary import build_vocabulary, generation_prompt


QUERY_ALIASES = {
    "video_conference_service": [
        "video conferencing", "video conferences", "video streams", "video traffic",
    ],
    "emergency_dispatch_service": [
        "emergency command", "emergency command services", "emergency traffic",
        "emergency dispatch traffic", "emergency dispatch voice", "critical dispatch flows",
    ],
    "congested": ["link congestion", "congestion occurs"],
    "priority_scheduling": [
        "prioritize emergency traffic",
        "prioritize emergency dispatch traffic",
        "give emergency traffic the highest priority",
    ],
    "backup_path": ["backup path", "precomputed backup path"],
    "path_protection": [
        "switch to a backup path",
        "switch traffic to a backup path",
        "switch video traffic to a backup path",
        "protection behavior",
    ],
}


def add_query_aliases(ontology):
    augmented = {concept: dict(info) for concept, info in ontology.items()}
    for concept, info in augmented.items():
        aliases = list(info.get("aliases", []) or [])
        spaced_concept = concept.replace("_", " ")
        if spaced_concept != concept:
            aliases.append(spaced_concept)
        aliases.extend(QUERY_ALIASES.get(concept, []))
        info["aliases"] = list(dict.fromkeys(aliases))
    return augmented


def add_explicit_query_concepts(intent, ontology):
    concepts = set(extract_ontology_concepts(intent, ontology))
    lowered_intent = intent.casefold()
    for concept, aliases in QUERY_ALIASES.items():
        if concept not in ontology:
            continue
        if any(
            re.search(r"(?<!\w)" + re.escape(alias.casefold()) + r"(?!\w)", lowered_intent)
            for alias in aliases
        ):
            concepts.add(concept)
    return [concept for concept in ontology if concept in concepts]


def source_evidence(chunk_id, chunk, channels, ontology):
    return {
        "chunk_id": chunk_id,
        "source_context_id": chunk.get("source_context_id") or chunk.get("id"),
        "text": chunk["content"],
        "source_document": chunk.get("source_document"),
        "source_section": chunk.get("source_section"),
        "source_url": chunk.get("source_url"),
        "retrieval_channels": channels,
        "mentioned_ontology_concepts": extract_ontology_concepts(
            chunk.get("content", ""), ontology
        ),
    }


async def prepare_translation_evidence(rag, intent, profile):
    """Return the filtered, source-linked evidence used for generation."""
    intent = intent.strip()
    if not intent or len(intent) > 6000:
        raise ValueError("Provide a nonempty intent of at most 6000 characters.")
    settings = profile["deployment_defaults"]
    query_concepts = add_explicit_query_concepts(intent, rag.ontology)
    policy_aware = profile.get("policy_aware_retrieval", False)
    hints = sorted(query_hints(intent, rag.ontology) - set(query_concepts)) if policy_aware else []
    query_concepts.extend(hints)
    services = explicit_services(intent, rag.ontology) if policy_aware else set()
    normalized_intent = intent
    if query_concepts:
        normalized_intent += "\nOntology concepts mentioned: " + ", ".join(query_concepts) + "."
    retrieval = await rag.aquery(normalized_intent, QueryParam(
        top_k=settings["top_k_per_channel"],
        max_token_for_text_unit=settings["text_candidate_tokens_per_channel"],
    ))
    budget = int(settings["selected_chunks"])
    if budget <= 0:
        raise ValueError("selected_chunks must be positive for the deployment evidence budget.")
    selected_text_units = {
        chunk["storage_chunk_id"]: chunk for chunk in retrieval["text_units"]
    }
    selected_text_units = dict(list(selected_text_units.items())[:budget])
    chunks = {
        chunk_id: source_evidence(
            chunk_id, chunk, chunk["retrieval_channels"], rag.ontology
        )
        for chunk_id, chunk in selected_text_units.items()
    }
    direct_source_ids = set(chunks)
    edges = []
    for edge in retrieval["hyperedges"][:settings["selected_hyperedges"]]:
        members = list(edge["entity_set"])
        edge_id = compute_mdhash_id(str(sorted(members)), prefix="rel-")
        if not edge["source_chunk_ids"]:
            continue
        retained_sources = [chunk_id for chunk_id in edge["source_chunk_ids"] if chunk_id in chunks]
        if not retained_sources:
            if len(chunks) >= budget:
                continue
            # Retain a representative source within the shared final budget.
            for chunk_id in edge["source_chunk_ids"]:
                chunk = await rag.text_chunks.get_by_id(chunk_id)
                if chunk is None:
                    raise RuntimeError(f"Missing indexed source chunk: {chunk_id}")
                missing = missing_joint_services(chunk["content"], services, rag.ontology)
                if not missing:
                    break
            else:
                continue
            selected_text_units[chunk_id] = {**chunk, "storage_chunk_id": chunk_id, "chunk_id": chunk_id}
            chunks[chunk_id] = source_evidence(
                chunk_id, chunk, edge["retrieval_channels"], rag.ontology
            )
            retained_sources.append(chunk_id)
        source_concepts = sorted({
            concept
            for chunk_id in retained_sources
            for concept in chunks[chunk_id].get("mentioned_ontology_concepts", [])
        })
        matched_members = sorted(set(members) & set(source_concepts))
        if not matched_members:
            grounding_status = "no_ontology_concept_mention"
        elif len(matched_members) < len(set(members)):
            grounding_status = "partial_ontology_concept_mention"
        else:
            grounding_status = "all_edge_concepts_mentioned"
        grounding = {
            "status": grounding_status,
            "source_concepts": source_concepts,
            "matched_edge_members": matched_members,
            "unmatched_edge_members": sorted(set(members) - set(matched_members)),
            "interpretation": (
                "Lexical ontology-mention diagnostic only; it does not establish semantic entailment."
            ),
        }
        edges.append({
            "edge_id": edge_id,
            "members": edge["entity_set"],
            "cardinality": edge["arity"],
            "weight": edge["weight"],
            "initial_retrieval_rank": edge["initial_retrieval_rank"],
            "score": edge["rerank_score"],
            "score_terms": edge["rerank_features"],
            "retrieval_channels": edge["retrieval_channels"],
            "relation_assertions": edge["relation_assertions"],
            "source_chunk_ids": retained_sources,
            "source_grounding": grounding,
        })
    if len(chunks) > budget or any(set(edge["source_chunk_ids"]) - chunks.keys() for edge in edges):
        raise RuntimeError("The final evidence package violates its source budget or provenance contract.")
    supported_concepts = {concept for edge in edges for concept in edge["members"]} | {
        concept for chunk in chunks.values() for concept in chunk["mentioned_ontology_concepts"]
    }
    retained_entities = [item for item in retrieval["entities"] if item["entity_name"] in supported_concepts]
    if policy_aware and any(
        missing_joint_services(c["text"], services, rag.ontology) for c in chunks.values()
    ):
        raise RuntimeError("An inapplicable joint policy reached the evidence package.")
    evidence = {
        "query_concepts": query_concept_groups(normalized_intent, rag.ontology),
        "retrieved_nodes": [
            {"id": item["entity_name"], "type": item["entity_type"], "channels": item["retrieval_channels"]}
            for item in retained_entities
        ],
        "reranked_hyperedges": edges,
        "source_chunks": list(chunks.values()),
    }
    generation_edges = [
        edge for edge in edges
        if edge["source_grounding"]["status"] != "no_ontology_concept_mention"
    ]
    generation_source_ids = direct_source_ids | {
        chunk_id
        for edge in generation_edges
        for chunk_id in edge["source_chunk_ids"]
    }
    generation_evidence = {
        **evidence,
        "reranked_hyperedges": generation_edges,
        "source_chunks": [
            chunk for chunk in evidence["source_chunks"]
            if chunk["chunk_id"] in generation_source_ids
        ],
    }
    return generation_evidence


async def translate(intent, evidence, contexts, ontology, schema, chat, settings):
    """Use only the intent, retrieved evidence and knowledge vocabulary at inference."""
    instructions = translation_instructions(contexts, ontology, schema)
    prompt = serialize_prompt(intent, evidence)
    raw = await chat(prompt, system_prompt=instructions,
                     max_tokens=settings["generation_max_completion_tokens"])
    check = refine_translation(intent, raw, evidence, ontology, contexts)
    if check["status"] == "invalid_frame":
        raise ValueError("The model did not return a valid intent frame.")
    frame = json.loads(check.pop("response"))["intent_frame"]
    return {"intent_frame": frame, "verification": check, "evidence": evidence}


def translation_instructions(contexts, ontology, schema):
    instructions = generation_prompt(ontology, build_vocabulary(contexts, schema))
    instructions += (
        "\nUse constraint_concepts only for separately requested concepts. "
        "Never repeat a target there or infer one from an action. "
        "Apply a conditional rule only when the intent supplies its required services "
        "and trigger. A scheduling action alone specifies no priority level."
    )
    return instructions


def serialize_prompt(intent, evidence):
    return json.dumps({"intent": intent, "evidence": evidence},
                      ensure_ascii=False, separators=(",", ":"))
