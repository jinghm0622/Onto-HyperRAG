import argparse
import json
import math
import random
import re
import sys
from decimal import Decimal, InvalidOperation
from collections import Counter, defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from hyperrag.ontology import extract_ontology_mentions, resolve_ontology_concept


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_set(values):
    normalized = []
    for value in values:
        if value and value not in normalized:
            normalized.append(value)
    return set(normalized)


def normalize_constraint_token(value):
    if value in (None, ""):
        return None
    text = str(value).strip().lower()
    text = text.replace(" ", "")
    text = text.replace("_", "_")
    text = text.replace(">=", ">=")
    text = text.replace("<=", "<=")
    text = text.replace("\u2264", "<=").replace("\u2265", ">=").replace("==", "=")
    text = re.sub(r"\s+", "", text)
    return text or None


def normalize_constraint_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)
    if value in (None, ""):
        return None
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "_", text)
    return text or None


def add_normalized_constraint_terms(terms, constraints):
    if constraints in (None, ""):
        return
    if isinstance(constraints, dict):
        for key, value in constraints.items():
            key_token = normalize_constraint_token(key)
            if isinstance(value, dict):
                op = value.get("op") or value.get("operator") or value.get("cmp")
                val = value.get("value")
                unit = value.get("unit")
                val_token = normalize_constraint_value(val)
                if key_token and op and val_token:
                    terms.add(f"{key_token}{op}{val_token}{normalize_constraint_value(unit) or ''}")
                elif key_token and val_token:
                    terms.add(f"{key_token}={val_token}")
                if not {"op", "operator", "cmp", "value", "unit"} & set(value):
                    add_normalized_constraint_terms(terms, value)
            elif isinstance(value, list):
                for item in value:
                    add_normalized_constraint_terms(terms, item)
            else:
                value_token = normalize_constraint_value(value)
                if key_token and value_token:
                    terms.add(f"{key_token}={value_token}")
    elif isinstance(constraints, list):
        for value in constraints:
            add_normalized_constraint_terms(terms, value)
    else:
        token = normalize_constraint_token(constraints)
        if token:
            terms.add(token)


_CONDITION_NUMBER_RE = re.compile(
    r"^\s*(<=|>=|<|>|=|==|\u2264|\u2265)?\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*"
    r"([^\d\s].*?)?\s*$"
)


def normalize_condition_key(value):
    """Normalize a condition attribute while preserving its identity."""
    text = str(value or "").strip().casefold()
    text = re.sub(r"[\s-]+", "_", text)
    return text.strip("_")


def normalize_condition_operator(value):
    if value in (None, ""):
        return None
    operator = str(value).strip()
    return {"\u2264": "<=", "\u2265": ">=", "==": "="}.get(operator, operator)


def normalize_condition_number(value):
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite():
        return None
    normalized = format(number.normalize(), "f")
    return "0" if normalized in {"-0", ""} else normalized


def canonical_condition_value(attribute, raw_value):
    """Serialize one condition with its attribute, operator, value, and unit.

    Operators remain distinct (`<` is not `<=`). Units are whitespace-
    normalized but not converted; their spelling and case remain part of the
    exact-match value.
    """
    attribute = normalize_condition_key(attribute) or "condition"
    operator = None
    value = None
    unit = None

    invalid = False
    if isinstance(raw_value, dict) and (
        {"op", "operator", "cmp", "value", "unit"} & set(raw_value)
    ):
        operators = [normalize_condition_operator(raw_value.get(field))
                     for field in ("op", "operator", "cmp") if raw_value.get(field) not in (None, "")]
        operator = operators[0] if operators else None
        invalid = len(set(operators)) > 1
        raw_unit = raw_value.get("unit")
        unit = re.sub(r"\s+", "", str(raw_unit)) if raw_unit not in (None, "") else None
        raw_number_or_text = raw_value.get("value")
    else:
        raw_number_or_text = raw_value

    if isinstance(raw_number_or_text, bool):
        value = str(raw_number_or_text).lower()
    elif isinstance(raw_number_or_text, (int, float, Decimal)):
        value = normalize_condition_number(raw_number_or_text)
    elif raw_number_or_text not in (None, ""):
        text = str(raw_number_or_text).strip()
        text = text.replace("\u2264", "<=").replace("\u2265", ">=").replace("==", "=")
        match = _CONDITION_NUMBER_RE.fullmatch(text)
        if match:
            inline_op = normalize_condition_operator(match.group(1))
            inline_unit = re.sub(r"\s+", "", match.group(3) or "") or None
            if ((inline_op and operator and inline_op != operator)
                    or (inline_unit and unit and inline_unit != unit)):
                invalid = True
            operator = operator or inline_op
            unit = unit or inline_unit
            value = normalize_condition_number(match.group(2))
        if value is None:
            value = re.sub(r"\s+", " ", text).casefold()

    condition = {"attribute": attribute, "operator": operator, "value": value, "unit": unit}
    if invalid:
        # Keep the disputed prediction as an FP instead of silently choosing a bound.
        condition["conflicting_fields"] = {k: str(v) for k, v in raw_value.items()}
    return json.dumps(
        condition,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonicalize_conditions(constraints):
    """Convert a constraint map/list into canonical condition values."""
    conditions = set()

    def add(attribute, value):
        if isinstance(value, list):
            for item in value:
                add(attribute, item)
            return
        conditions.add(canonical_condition_value(attribute, value))

    def add_item(item):
        if isinstance(item, dict):
            attribute = (
                item.get("attribute")
                or item.get("name")
                or item.get("key")
            )
            if attribute and {"op", "operator", "cmp", "value", "unit"} & set(item):
                add(attribute, item)
                return
            for key, value in item.items():
                if key not in {"op", "operator", "cmp", "value", "unit"}:
                    add(key, value)
            return
        if item not in (None, ""):
            text = str(item).strip()
            match = re.match(r"^(.+?)\s*(<=|>=|<|>|=|≤|≥|==)\s*(.+)$", text)
            if match:
                add(match.group(1), match.group(2) + match.group(3))
            else:
                add("condition", text)

    if isinstance(constraints, dict):
        if {"op", "operator", "cmp", "value", "unit"} & set(constraints):
            add_item(constraints)
        else:
            for key, value in constraints.items():
                add(key, value)
    elif isinstance(constraints, list):
        for item in constraints:
            add_item(item)
    elif constraints not in (None, ""):
        add_item(constraints)
    return conditions


def parse_response_json(response: str):
    if not response:
        return None
    text = str(response).strip()
    fence_match = re.search(
        r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        text = fence_match.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def validate_intent_frame_schema(frame):
    """Check the shared JSON output schema used by all end-to-end methods."""
    if not isinstance(frame, dict):
        return False
    allowed_keys = {
        "service",
        "services",
        "source",
        "destination",
        "constraint_concepts",
        "constraints",
        "actions",
        "resources",
        "conditions",
    }
    if set(frame) - allowed_keys:
        return False
    if not ("service" in frame or "services" in frame):
        return False
    for key in ("constraint_concepts", "constraints", "actions", "resources"):
        if key not in frame:
            return False

    def is_string_or_string_list(value, allow_none=False):
        if value is None:
            return allow_none
        if isinstance(value, str):
            return True
        return isinstance(value, list) and all(isinstance(item, str) for item in value)

    if "service" in frame and not is_string_or_string_list(
        frame["service"], allow_none=True
    ):
        return False
    if "services" in frame and not (
        isinstance(frame["services"], list)
        and all(isinstance(item, str) for item in frame["services"])
    ):
        return False
    for key in ("constraint_concepts", "actions", "resources"):
        if not (
            isinstance(frame[key], list)
            and all(isinstance(item, str) for item in frame[key])
        ):
            return False
    if "conditions" in frame and not (
        isinstance(frame["conditions"], list)
        and all(isinstance(item, str) for item in frame["conditions"])
    ):
        return False
    return isinstance(frame["constraints"], dict)


def canonicalize_concepts(values, ontology, expected_type):
    if values is None:
        values = []
    if isinstance(values, (str, dict)):
        values = [values]

    concepts = []
    for value in values:
        if isinstance(value, dict):
            text = json.dumps(value, ensure_ascii=False)
            candidates = list(value.keys()) + extract_ontology_mentions(text, ontology)
        else:
            text = str(value)
            resolved = resolve_ontology_concept(text, ontology)
            candidates = ([resolved] if resolved else []) + extract_ontology_mentions(
                text, ontology
            )
        for candidate in candidates:
            if (
                candidate
                and ontology.get(candidate, {}).get("type") == expected_type
                and candidate not in concepts
            ):
                concepts.append(candidate)
    return set(concepts)


def canonicalize_predicted_concepts(values, ontology):
    """Normalize predicted concepts while retaining incorrect values as FPs.

    Exact ontology IDs and aliases map to their canonical IDs. A valid concept
    placed in the wrong slot remains a prediction, and unknown non-empty
    values are retained as normalized text. Exact triple matching can then
    count both cases as false positives instead of silently discarding them.
    """
    if values is None:
        values = []
    if not isinstance(values, (list, tuple, set)):
        values = [values]

    concepts = set()
    for value in values:
        if isinstance(value, dict):
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        else:
            text = str(value).strip()
        if not text:
            continue
        resolved = resolve_ontology_concept(text, ontology)
        if resolved:
            concepts.add(resolved)
        else:
            normalized = re.sub(r"\s+", "_", text.casefold()).strip("_")
            if normalized:
                concepts.add(normalized)
    return concepts


def as_list(value):
    if value in (None, ""):
        return []
    return value if isinstance(value, list) else [value]


def flatten_retrieved_concepts(retrieval, ontology):
    if not isinstance(retrieval, dict):
        return set()
    concepts = []
    for entity in retrieval.get("entities", []):
        entity_name = entity.get("entity_name")
        if entity_name:
            concepts.append(entity_name)
    for hyperedge in retrieval.get("hyperedges", []):
        for concept in hyperedge.get("entity_set", []):
            concepts.append(concept)
    for text_unit in retrieval.get("text_units", []):
        metadata_concepts = (
            text_unit.get("concepts")
            or text_unit.get("ontology_concepts")
            or []
        )
        if metadata_concepts:
            concepts.extend(metadata_concepts)
        else:
            concepts.extend(
                extract_ontology_mentions(text_unit.get("content", ""), ontology)
            )
    return normalize_set(concepts)


def f1_score(gold_set, pred_set):
    if not gold_set and not pred_set:
        return 1.0
    if not gold_set or not pred_set:
        return 0.0
    overlap = len(gold_set & pred_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_set)
    recall = overlap / len(gold_set)
    return 2 * precision * recall / (precision + recall)


def complete_prf_score(gold_set, pred_set):
    if not gold_set and not pred_set:
        return 1.0, 1.0, 1.0
    if not gold_set or not pred_set:
        return 0.0, 0.0, 0.0
    overlap = len(gold_set & pred_set)
    precision = overlap / len(pred_set)
    recall = overlap / len(gold_set)
    if overlap == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def prf_score(gold_set, pred_set):
    if not gold_set:
        return None, None, None
    if not pred_set:
        return 0.0, 0.0, 0.0
    overlap = len(gold_set & pred_set)
    precision = overlap / len(pred_set) if pred_set else 0.0
    recall = overlap / len(gold_set)
    if overlap == 0:
        return precision, recall, 0.0
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def exact_match(gold_set, pred_set):
    return 1.0 if gold_set == pred_set else 0.0


FIVE_SLOT_TYPES = (
    "service",
    "constraint_concept",
    "constraint_value",
    "action",
    "resource",
)
# Other datasets annotate runtime states in `intent_frame.conditions`.
SLOT_TYPES = (*FIVE_SLOT_TYPES, "state")
SLOT_SCHEMAS = {"five": FIVE_SLOT_TYPES, "six": SLOT_TYPES}


def frame_triples(sample_id, frame_sets, *, slot_types=SLOT_TYPES):
    """Return exact (intent, slot, value) tuples for micro Slot-F1."""
    return {
        (str(sample_id), slot_name, str(value))
        for slot_name in slot_types
        for value in frame_sets.get(slot_name, set())
        if value not in (None, "")
    }


def set_prf_with_counts(gold_set, pred_set):
    """Return precision, recall, F1 and the counts needed for micro pooling."""
    true_positive = len(gold_set & pred_set)
    false_positive = len(pred_set - gold_set)
    false_negative = len(gold_set - pred_set)
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1, true_positive, false_positive, false_negative


def pooled_prf(items, prefix="slot"):
    """Compute a micro score from per-intent confusion counts."""
    true_positive = sum(int(item.get(f"{prefix}_true_positives", 0)) for item in items)
    false_positive = sum(int(item.get(f"{prefix}_false_positives", 0)) for item in items)
    false_negative = sum(int(item.get(f"{prefix}_false_negatives", 0)) for item in items)
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else 0.0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        f"{prefix}_precision": precision,
        f"{prefix}_recall": recall,
        f"{prefix}_f1": f1,
        f"{prefix}_true_positives": true_positive,
        f"{prefix}_false_positives": false_positive,
        f"{prefix}_false_negatives": false_negative,
    }


def gold_frame_sets(sample, ontology):
    """Build gold slots only from the structured intent-frame annotation.

    `gold_concepts` and `gold_constraints` remain available for retrieval and
    evidence metrics; they are not merged into Slot-F1. This avoids duplicate
    counting and keeps concept requirements separate from condition values.
    """
    frame = sample.get("intent_frame", {}) or {}
    service_values = as_list(frame.get("services")) + as_list(frame.get("service"))
    gold_services = canonicalize_concepts(service_values, ontology, "service")
    gold_constraint_concepts = canonicalize_concepts(
        as_list(frame.get("constraint_concepts")),
        ontology,
        "constraint",
    )
    gold_conditions = canonicalize_conditions(frame.get("constraints", {}))
    gold_actions = canonicalize_concepts(frame.get("actions", []), ontology, "action")
    gold_resources = canonicalize_concepts(
        frame.get("resources", []), ontology, "resource"
    )
    gold_states = canonicalize_concepts(
        frame.get("conditions", []), ontology, "state"
    )
    return {
        "service": gold_services,
        "constraint_concept": gold_constraint_concepts,
        "constraint_value": gold_conditions,
        "action": gold_actions,
        "resource": gold_resources,
        "state": gold_states,
    }


def predict_frame_sets(sample, ontology):
    retrieval = sample.get("retrieval", {})
    if not isinstance(retrieval, dict):
        return {
            slot_type: set() for slot_type in SLOT_TYPES
        }, "retrieval_failure", False
    response = retrieval.get("response") if isinstance(retrieval, dict) else None
    if response is not None:
        parsed_response = parse_response_json(response)
        if not parsed_response:
            return {
                slot_type: set() for slot_type in SLOT_TYPES
            }, "invalid_llm_response", False

        predicted_frame = parsed_response.get("intent_frame", {})
        if not isinstance(predicted_frame, dict):
            predicted_frame = {}
        schema_valid = validate_intent_frame_schema(predicted_frame)
        services = canonicalize_predicted_concepts(
            as_list(predicted_frame.get("services"))
            + as_list(predicted_frame.get("service")),
            ontology,
        )
        constraint_concepts = canonicalize_predicted_concepts(
            predicted_frame.get("constraint_concepts", []),
            ontology,
        )
        conditions = canonicalize_conditions(predicted_frame.get("constraints", {}))
        actions = canonicalize_predicted_concepts(
            predicted_frame.get("actions", []), ontology
        )
        resources = canonicalize_predicted_concepts(
            predicted_frame.get("resources", []), ontology
        )
        states = canonicalize_predicted_concepts(
            predicted_frame.get("conditions", []), ontology
        )
        return {
            "service": services,
            "constraint_concept": constraint_concepts,
            "constraint_value": conditions,
            "action": actions,
            "resource": resources,
            "state": states,
        }, "llm_response", schema_valid

    evidence_pack = sample.get("retrieval", {}).get("ontology_evidence_pack", {})
    predicted_frame = evidence_pack.get("predicted_intent_frame", {})
    if predicted_frame:
        services = normalize_set(
            predicted_frame.get("services")
            or ([predicted_frame.get("service")] if predicted_frame.get("service") else [])
        )
        constraint_concepts = canonicalize_concepts(
            predicted_frame.get("constraint_concepts", []),
            ontology,
            "constraint",
        )
        conditions = canonicalize_conditions(predicted_frame.get("constraints", {}))
        actions = normalize_set(predicted_frame.get("actions", []))
        resources = normalize_set(predicted_frame.get("resources", []))
        states = canonicalize_concepts(
            predicted_frame.get("conditions", []), ontology, "state"
        )
        return {
            "service": services,
            "constraint_concept": constraint_concepts,
            "constraint_value": conditions,
            "action": actions,
            "resource": resources,
            "state": states,
        }, "evidence_pack", False

    retrieved_concepts = flatten_retrieved_concepts(
        sample.get("retrieval", {}), ontology
    )
    grouped = defaultdict(set)
    for concept in retrieved_concepts:
        concept_type = ontology.get(concept, {}).get("type", "unknown")
        grouped[concept_type].add(concept)
    return {
        "service": grouped.get("service", set()),
        "constraint_concept": grouped.get("constraint", set()),
        "constraint_value": set(),
        "action": grouped.get("action", set()),
        "resource": grouped.get("resource", set()),
        "state": grouped.get("state", set()),
    }, "retrieval_fallback", False


def add_constraint_terms(terms, constraints):
    if isinstance(constraints, dict):
        for key, value in constraints.items():
            if key:
                terms.add(str(key))
            if value:
                terms.add(str(value))
                terms.add(f"{key}={value}")
    elif isinstance(constraints, list):
        for value in constraints:
            if isinstance(value, dict):
                add_constraint_terms(terms, value)
            elif value:
                terms.add(str(value))


def implicit_requirement_sets(sample, predicted_sets):
    gold = normalize_set(sample.get("implicit_requirements", []))
    if not gold:
        return gold, set()

    predicted = set()
    for values in predicted_sets.values():
        predicted.update(values)

    retrieval = sample.get("retrieval", {})
    if not isinstance(retrieval, dict):
        retrieval = {}
    evidence_pack = retrieval.get("ontology_evidence_pack", {})
    predicted_frame = evidence_pack.get("predicted_intent_frame", {})

    for key in ["services", "constraint_concepts", "actions", "resources"]:
        value = predicted_frame.get(key, [])
        if isinstance(value, list):
            predicted.update(str(item) for item in value if item)
    if predicted_frame.get("service"):
        predicted.add(str(predicted_frame["service"]))

    add_constraint_terms(predicted, predicted_frame.get("constraints", {}))
    add_constraint_terms(predicted, predicted_frame.get("constraint_facts", []))
    add_constraint_terms(predicted, evidence_pack.get("constraint_facts", []))

    for entity in retrieval.get("entities", []):
        entity_name = entity.get("entity_name")
        if entity_name:
            predicted.add(entity_name)
    for hyperedge in retrieval.get("hyperedges", []):
        for concept in hyperedge.get("entity_set", []):
            if concept:
                predicted.add(concept)
        add_constraint_terms(predicted, hyperedge.get("constraints", []))

    return gold, normalize_set(predicted)


def evaluate_sample(sample, ontology, *, slot_types=SLOT_TYPES):
    gold_sets = gold_frame_sets(sample, ontology)
    predicted_sets, prediction_source, structured_json_valid = predict_frame_sets(
        sample, ontology
    )
    gold_ontology_concepts = {
        concept
        for concept in normalize_set(sample.get("gold_concepts", []))
        if concept in ontology
    }
    predicted_ontology_concepts = {
        concept
        for values in predicted_sets.values()
        for concept in values
        if concept in ontology
    }
    (
        ontology_concept_precision,
        ontology_concept_recall,
        ontology_concept_f1,
        ontology_concept_true_positives,
        ontology_concept_false_positives,
        ontology_concept_false_negatives,
    ) = set_prf_with_counts(gold_ontology_concepts, predicted_ontology_concepts)

    service_em = exact_match(gold_sets["service"], predicted_sets["service"])
    service_precision, service_recall, service_f1 = complete_prf_score(
        gold_sets["service"], predicted_sets["service"]
    )
    constraint_concept_precision, constraint_concept_recall, constraint_concept_f1 = complete_prf_score(
        gold_sets["constraint_concept"], predicted_sets["constraint_concept"]
    )
    constraint_value_precision, constraint_value_recall, constraint_value_f1 = complete_prf_score(
        gold_sets["constraint_value"], predicted_sets["constraint_value"]
    )
    gold_constraint_slots = {
        *(f"concept:{value}" for value in gold_sets["constraint_concept"]),
        *(f"condition:{value}" for value in gold_sets["constraint_value"]),
    }
    predicted_constraint_slots = {
        *(f"concept:{value}" for value in predicted_sets["constraint_concept"]),
        *(f"condition:{value}" for value in predicted_sets["constraint_value"]),
    }
    constraint_precision, constraint_recall, constraint_f1 = complete_prf_score(
        gold_constraint_slots, predicted_constraint_slots
    )
    action_precision, action_recall, action_f1 = complete_prf_score(
        gold_sets["action"], predicted_sets["action"]
    )
    resource_precision, resource_recall, resource_f1 = complete_prf_score(
        gold_sets["resource"], predicted_sets["resource"]
    )
    state_precision, state_recall, state_f1 = complete_prf_score(
        gold_sets["state"], predicted_sets["state"]
    )
    intent_frame_em = 1.0 if all(
        gold_sets[key] == predicted_sets[key] for key in slot_types
    ) else 0.0
    # Keep the field-wise macro score for diagnosis. Slot-F1 is the final
    # (intent, slot, value) metric for parsed LLM outputs; on retrieval-only
    # rows it remains a legacy proxy, since retrieval does not generate values.
    field_scores = {
        "service": (service_precision, service_recall, service_f1),
        "constraint_concept": (constraint_concept_precision, constraint_concept_recall, constraint_concept_f1),
        "constraint_value": (constraint_value_precision, constraint_value_recall, constraint_value_f1),
        "action": (action_precision, action_recall, action_f1),
        "resource": (resource_precision, resource_recall, resource_f1),
        "state": (state_precision, state_recall, state_f1),
    }
    selected_scores = [field_scores[slot] for slot in slot_types]
    field_macro_precision, field_macro_recall, field_macro_f1 = (
        sum(scores) / len(slot_types) for scores in zip(*selected_scores)
    )
    gold_triples = frame_triples(sample.get("id"), gold_sets, slot_types=slot_types)
    predicted_triples = frame_triples(sample.get("id"), predicted_sets, slot_types=slot_types)
    (
        slot_precision,
        slot_recall,
        slot_f1,
        slot_true_positives,
        slot_false_positives,
        slot_false_negatives,
    ) = set_prf_with_counts(gold_triples, predicted_triples)
    implicit_gold, implicit_pred = implicit_requirement_sets(sample, predicted_sets)
    implicit_precision, implicit_recall, implicit_f1 = prf_score(implicit_gold, implicit_pred)

    return {
        "id": sample.get("id"),
        "category": sample.get("category"),
        "complexity": sample.get("complexity"),
        "task_type": sample.get("task_type", "intent_translation"),
        "input_specificity": sample.get("input_specificity", "explicit"),
        "intent_frame_em": intent_frame_em,
        "service_em": service_em,
        "service_precision": service_precision,
        "service_recall": service_recall,
        "service_f1": service_f1,
        "constraint_concept_precision": constraint_concept_precision,
        "constraint_concept_recall": constraint_concept_recall,
        "constraint_concept_f1": constraint_concept_f1,
        "constraint_value_precision": constraint_value_precision,
        "constraint_value_recall": constraint_value_recall,
        "constraint_value_f1": constraint_value_f1,
        "constraint_precision": constraint_precision,
        "constraint_recall": constraint_recall,
        "constraint_f1": constraint_f1,
        "action_precision": action_precision,
        "action_recall": action_recall,
        "action_f1": action_f1,
        "resource_precision": resource_precision,
        "resource_recall": resource_recall,
        "resource_f1": resource_f1,
        "state_precision": state_precision,
        "state_recall": state_recall,
        "state_f1": state_f1,
        "ontology_concept_precision": ontology_concept_precision,
        "ontology_concept_recall": ontology_concept_recall,
        "ontology_concept_f1": ontology_concept_f1,
        "ontology_concept_true_positives": ontology_concept_true_positives,
        "ontology_concept_false_positives": ontology_concept_false_positives,
        "ontology_concept_false_negatives": ontology_concept_false_negatives,
        "field_macro_precision": field_macro_precision,
        "field_macro_recall": field_macro_recall,
        "field_macro_f1": field_macro_f1,
        "slot_precision": slot_precision,
        "slot_recall": slot_recall,
        "slot_f1": slot_f1,
        "slot_true_positives": slot_true_positives,
        "slot_false_positives": slot_false_positives,
        "slot_false_negatives": slot_false_negatives,
        "gold_slot_count": len(gold_triples),
        "gold_slot_counts": {
            slot_type: len(gold_sets[slot_type]) for slot_type in slot_types
        },
        "implicit_requirement_precision": implicit_precision,
        "implicit_requirement_recall": implicit_recall,
        "implicit_requirement_f1": implicit_f1,
        "structured_json_valid": 1.0 if structured_json_valid else 0.0,
        "prediction_source": prediction_source,
        "implicit_requirement_gold": sorted(implicit_gold),
        "implicit_requirement_predicted": sorted(implicit_pred),
        "predicted_frame": {key: sorted(value) for key, value in predicted_sets.items()},
        "gold_frame": {key: sorted(value) for key, value in gold_sets.items()},
    }


def summarize(items, *, slot_types=SLOT_TYPES):
    metrics = [
        "intent_frame_em",
        "service_em",
        "service_precision",
        "service_recall",
        "service_f1",
        "constraint_concept_precision",
        "constraint_concept_recall",
        "constraint_concept_f1",
        "constraint_value_precision",
        "constraint_value_recall",
        "constraint_value_f1",
        "constraint_precision",
        "constraint_recall",
        "constraint_f1",
        "action_precision",
        "action_recall",
        "action_f1",
        "resource_precision",
        "resource_recall",
        "resource_f1",
        "state_precision",
        "state_recall",
        "state_f1",
        "ontology_concept_precision",
        "ontology_concept_recall",
        "ontology_concept_f1",
        "field_macro_precision",
        "field_macro_recall",
        "field_macro_f1",
        "slot_precision",
        "slot_recall",
        "slot_f1",
        "implicit_requirement_precision",
        "implicit_requirement_recall",
        "implicit_requirement_f1",
        "structured_json_valid",
    ]
    if not items:
        return {}
    output = {}
    for metric in metrics:
        values = [item[metric] for item in items if item.get(metric) is not None]
        if values:
            output[metric] = round(sum(values) / len(values), 4)
    # Slot-F1 is the end-to-end metric when the prediction source is a parsed
    # structured LLM response. Retrieval-only runs also retain it as a legacy
    # proxy; ontology_concept_f1 is the aligned retrieval metric in that case.
    slot_macro_f1 = output.get("slot_f1", 0.0)
    ontology_concept_macro_f1 = output.get("ontology_concept_f1", 0.0)
    output.update(
        {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in pooled_prf(items, prefix="slot").items()
        }
    )
    output.update(
        {
            key: round(value, 4) if isinstance(value, float) else value
            for key, value in pooled_prf(items, prefix="ontology_concept").items()
        }
    )
    output["slot_macro_f1"] = slot_macro_f1
    output["ontology_concept_macro_f1"] = ontology_concept_macro_f1
    output["gold_slot_count"] = sum(
        int(item.get("gold_slot_count", 0)) for item in items
    )
    output["gold_slot_counts_by_type"] = {
        slot_type: sum(
            int((item.get("gold_slot_counts") or {}).get(slot_type, 0))
            for item in items
        )
        for slot_type in slot_types
    }
    return output


def bootstrap_confidence_intervals(items, metric_names, samples, seed, confidence_level, *, slot_types=SLOT_TYPES):
    """Percentile bootstrap CIs with sampling at the intent level.

    Intents, not individual slots, are resampled.  This preserves the
    correlation among slots from the same query and is the appropriate unit
    for the small intent test set.
    """
    if not items or samples <= 0:
        return {}
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    rng = random.Random(seed)
    draws = {metric: [] for metric in metric_names}
    for _ in range(samples):
        sampled_items = [items[rng.randrange(len(items))] for _ in items]
        summary = summarize(sampled_items, slot_types=slot_types)
        for metric in metric_names:
            value = summary.get(metric)
            if value is not None:
                draws[metric].append(float(value))

    alpha = (1.0 - confidence_level) / 2.0
    intervals = {}
    for metric, values in draws.items():
        if not values:
            continue
        values.sort()
        lower_index = max(0, math.floor(alpha * (len(values) - 1)))
        upper_index = min(len(values) - 1, math.ceil((1.0 - alpha) * (len(values) - 1)))
        intervals[metric] = {
            "level": confidence_level,
            "bootstrap_samples": samples,
            "seed": seed,
            "lower": round(values[lower_index], 4),
            "upper": round(values[upper_index], 4),
        }
    return intervals


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-file", required=True)
    parser.add_argument("--dataset-dir", default="datasets/intent_network")
    parser.add_argument("--slot-schema", choices=SLOT_SCHEMAS, default="six",
                        help="Use five for the V2 expanded Gold; six also scores network state.")
    parser.add_argument("--output", type=Path, help="Optional separate path for the metrics JSON.")
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Number of intent-level bootstrap resamples; set 0 to disable CIs.",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=20260923)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    return parser.parse_args()


def main():
    args = parse_args()
    result_file = Path(args.result_file)
    dataset_dir = Path(args.dataset_dir)
    slot_types = SLOT_SCHEMAS[args.slot_schema]

    results = load_json(result_file)
    ontology = load_json(dataset_dir / "intent_network_ontology.json")

    per_sample = [evaluate_sample(sample, ontology, slot_types=slot_types) for sample in results]
    by_category = defaultdict(list)
    by_complexity = defaultdict(list)
    by_task_type = defaultdict(list)
    by_input_specificity = defaultdict(list)
    for item in per_sample:
        by_category[item["category"]].append(item)
        by_complexity[item["complexity"]].append(item)
        by_task_type[item["task_type"]].append(item)
        by_input_specificity[item["input_specificity"]].append(item)

    output = {
        "metric_scope": {
            "slot_f1": (
                "Micro-F1 over exact (intent ID, slot type, canonical value) triples. "
                "For retrieval_fallback outputs it is a diagnostic proxy because "
                "retrieval does not generate structured conditions."
            ),
            "slot_schema_mode": args.slot_schema,
            "slot_schema": list(slot_types),
            "constraint_value_matching": (
                "Constraint values include normalized attribute, comparator, value, "
                "and unit. Comparator distinctions are preserved; units are not "
                "converted and their spelling/case are retained."
            ),
            "slot_matching": (
                "Exact match on (intent ID, slot type, canonical value); ontology "
                "concept slots use canonical ontology IDs."
            ),
            "gold_constraint_value_source": (
                "intent_frame.constraints only; gold_constraints is not pooled into Slot-F1"
            ),
            "gold_concept_slot_source": (
                "intent_frame.constraint_concepts only; gold_concepts is not pooled into Slot-F1"
            ),
            "ontology_concept_f1": (
                "Canonical ontology-concept overlap; use to compare retrieval-only "
                "runs, separately from full structured Slot-F1."
            ),
        },
        "overall": summarize(per_sample, slot_types=slot_types),
        "counts": {
            "samples": len(per_sample),
            "categories": dict(Counter(item["category"] for item in per_sample)),
            "complexities": dict(Counter(item["complexity"] for item in per_sample)),
            "task_types": dict(Counter(item["task_type"] for item in per_sample)),
            "input_specificities": dict(Counter(item["input_specificity"] for item in per_sample)),
        },
        "by_category": {
            key: summarize(value, slot_types=slot_types) for key, value in sorted(by_category.items())
        },
        "by_complexity": {
            key: summarize(value, slot_types=slot_types) for key, value in sorted(by_complexity.items())
        },
        "by_task_type": {
            key: summarize(value, slot_types=slot_types) for key, value in sorted(by_task_type.items())
        },
        "by_input_specificity": {
            key: summarize(value, slot_types=slot_types) for key, value in sorted(by_input_specificity.items())
        },
        "per_sample": per_sample,
    }
    ci_metrics = [
        "slot_precision",
        "slot_recall",
        "slot_f1",
        "constraint_concept_f1",
        "constraint_value_f1",
        "ontology_concept_precision",
        "ontology_concept_recall",
        "ontology_concept_f1",
        "field_macro_f1",
    ]
    output["confidence_intervals"] = {
        "unit": "intent",
        "method": "percentile_bootstrap",
        "overall": bootstrap_confidence_intervals(
            per_sample,
            ci_metrics,
            args.bootstrap_samples,
            args.bootstrap_seed,
            args.confidence_level,
            slot_types=slot_types,
        ),
        "by_complexity": {
            key: bootstrap_confidence_intervals(
                value,
                ci_metrics,
                args.bootstrap_samples,
                args.bootstrap_seed,
                args.confidence_level,
                slot_types=slot_types,
            )
            for key, value in sorted(by_complexity.items())
        },
    }

    output_path = args.output or result_file.with_name(f"{result_file.stem}_intent_metrics.json")
    if output_path.resolve() == result_file.resolve():
        raise ValueError("Metrics output must be separate from the original prediction file.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print(json.dumps(output["overall"], indent=2))
    print(f"Saved intent transformation metrics to {output_path}")


if __name__ == "__main__":
    main()
