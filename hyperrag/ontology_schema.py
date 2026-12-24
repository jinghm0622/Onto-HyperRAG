"""Small, explicit validation layer for ontology-guided hyperedges.

The ontology file maps identifiers to concept types.  This module keeps the
additional *construction* policy separate so that it can be versioned and
audited with an experiment, rather than remaining an undocumented prompt
instruction.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime


def _edge_members(edge):
    """Return member concepts from a list or a versioned edge record."""
    if isinstance(edge, dict):
        edge = (
            edge.get("members")
            or edge.get("entity_set")
            or edge.get("id_set")
            or []
        )
    return [str(value) for value in edge or [] if str(value).strip()]


def _validate_relation_assertions(edge, concepts, ontology, schema):
    """Validate optional typed binary assertions carried by a hyperedge.

    A high-order hyperedge remains an unordered member set. Typed assertions
    describe the semantic roles between members without changing incidence.
    Each assertion uses ``relation``, ``source`` and ``target`` fields.
    """
    if not isinstance(edge, dict):
        return [], 0

    assertions = list(edge.get("relation_assertions") or [])
    if edge.get("relation"):
        assertions.append(
            {
                "relation": edge.get("relation"),
                "source": edge.get("source"),
                "target": edge.get("target"),
            }
        )
    if not assertions:
        return [], 0

    signatures = schema.get("relation_signatures", {})
    member_set = set(concepts)
    reasons = []
    invalid_count = 0
    for index, assertion in enumerate(assertions):
        assertion_reasons = []
        if not isinstance(assertion, dict):
            assertion_reasons.append("assertion_must_be_object")
            relation = "<missing>"
            source = target = None
        else:
            relation = str(assertion.get("relation", "")).strip()
            source = str(assertion.get("source", "")).strip()
            target = str(assertion.get("target", "")).strip()

        signature = signatures.get(relation)
        if not relation:
            assertion_reasons.append("missing_relation_name")
        elif signature is None:
            assertion_reasons.append(f"unknown_relation:{relation}")
        if not source:
            assertion_reasons.append("missing_source")
        if not target:
            assertion_reasons.append("missing_target")
        if source and source not in member_set:
            assertion_reasons.append(f"source_not_in_hyperedge:{source}")
        if target and target not in member_set:
            assertion_reasons.append(f"target_not_in_hyperedge:{target}")
        if source and target and source == target:
            assertion_reasons.append("self_relation")

        if signature is not None:
            if source in ontology:
                source_type = ontology[source].get("type")
                allowed_source_types = set(signature.get("source_types", []))
                if allowed_source_types and source_type not in allowed_source_types:
                    assertion_reasons.append(
                        f"invalid_source_type:{source_type}:{relation}"
                    )
            if target in ontology:
                target_type = ontology[target].get("type")
                allowed_target_types = set(signature.get("target_types", []))
                if allowed_target_types and target_type not in allowed_target_types:
                    assertion_reasons.append(
                        f"invalid_target_type:{target_type}:{relation}"
                    )

        if assertion_reasons:
            invalid_count += 1
            reasons.extend(
                f"relation_assertion[{index}]:{reason}"
                for reason in assertion_reasons
            )
    return reasons, invalid_count


def _validate_temporal_observations(edge, concept_types):
    """Validate optional event observations attached to a source-scoped edge.

    Static knowledge edges need no timestamp. When an edge carries observed
    state changes, each observation must retain its source and timezone-aware
    event time so separate network events are not collapsed into an timeless
    concept co-occurrence.
    """
    if not isinstance(edge, dict):
        return [], 0
    observations = edge.get("temporal_observations") or []
    if not observations:
        return [], 0
    reasons = []
    invalid_count = 0
    if "state" not in concept_types:
        reasons.append("temporal_observation_requires_state_concept")
    for index, observation in enumerate(observations):
        item_reasons = []
        if not isinstance(observation, dict):
            item_reasons.append("observation_must_be_object")
            observation = {}
        event_time = str(observation.get("event_time", "")).strip()
        source_id = str(observation.get("source_id", "")).strip()
        if not event_time:
            item_reasons.append("missing_event_time")
        else:
            try:
                parsed = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    item_reasons.append("event_time_requires_timezone")
            except ValueError:
                item_reasons.append("event_time_must_be_iso8601")
        if not source_id:
            item_reasons.append("missing_observation_source_id")
        observed_at = str(observation.get("observed_at", "")).strip()
        if observed_at:
            try:
                parsed = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    item_reasons.append("observed_at_requires_timezone")
            except ValueError:
                item_reasons.append("observed_at_must_be_iso8601")
        if item_reasons:
            invalid_count += 1
            reasons.extend(
                f"temporal_observation[{index}]:{reason}"
                for reason in item_reasons
            )
    return reasons, invalid_count


def validate_hyperedge(entity_set, ontology, schema=None, *, primary=True):
    """Validate one canonical hyperedge and return machine-readable reasons.

    ``primary=False`` is for auxiliary pairwise projections.  They remain
    legal graph-baseline artifacts but are not counted as higher-order factual
    units.
    """
    schema = schema or {}
    rules = schema.get("hyperedge_rules", {}) if isinstance(schema, dict) else {}
    edge_record = entity_set
    concepts = _edge_members(entity_set)
    concept_types = [ontology.get(concept, {}).get("type") for concept in concepts]
    reasons = []

    if len(set(concepts)) != len(concepts):
        reasons.append("duplicate_concept")
    unknown_concepts = sorted(
        {concept for concept in concepts if concept not in ontology}
    )
    if unknown_concepts:
        reasons.append("unknown_concept:" + ",".join(unknown_concepts))

    allowed_types = set(rules.get("allowed_types", []))
    if allowed_types:
        unsupported = sorted(
            {
                concept_type
                for concept_type in concept_types
                if concept_type and concept_type not in allowed_types
            }
        )
        if unsupported:
            reasons.append("unsupported_type:" + ",".join(unsupported))

    if primary and len(concepts) < int(rules.get("min_primary_arity", 3)):
        reasons.append("primary_arity_below_minimum")
    if not primary and len(concepts) < int(rules.get("min_auxiliary_arity", 2)):
        reasons.append("auxiliary_arity_below_minimum")

    type_counter = Counter(type_name for type_name in concept_types if type_name)
    for required_type in rules.get("required_primary_types", []) if primary else []:
        if not type_counter.get(required_type):
            reasons.append(f"missing_required_type:{required_type}")
    required_any = rules.get("required_primary_any_of", []) if primary else []
    if required_any and not any(type_counter.get(type_name) for type_name in required_any):
        reasons.append("missing_required_type_group:" + ",".join(required_any))

    relation_reasons, invalid_relation_assertions = _validate_relation_assertions(
        edge_record, concepts, ontology, schema
    )
    reasons.extend(relation_reasons)
    temporal_reasons, invalid_temporal_observations = _validate_temporal_observations(
        edge_record, concept_types
    )
    reasons.extend(temporal_reasons)

    return {
        "valid": not reasons,
        "reasons": reasons,
        "arity": len(concepts),
        "concepts": concepts,
        "type_counts": dict(sorted(type_counter.items())),
        "relation_assertion_count": (
            len(edge_record.get("relation_assertions") or [])
            + int(bool(edge_record.get("relation")))
            if isinstance(edge_record, dict)
            else 0
        ),
        "invalid_relation_assertion_count": invalid_relation_assertions,
        "temporal_observation_count": (
            len(edge_record.get("temporal_observations") or [])
            if isinstance(edge_record, dict)
            else 0
        ),
        "invalid_temporal_observation_count": invalid_temporal_observations,
    }
