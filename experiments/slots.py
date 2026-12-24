"""Canonical matching for distinct (intent, slot type, value) triples."""

import json
import re
from decimal import Decimal, InvalidOperation

from hyperrag.ontology import extract_ontology_mentions, resolve_ontology_concept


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


def frame_triples(sample_id, frame_sets, *, slot_types=FIVE_SLOT_TYPES):
    """Return exact (intent, slot, value) tuples for micro Slot-F1."""
    return {
        (str(sample_id), slot_name, str(value))
        for slot_name in slot_types
        for value in frame_sets.get(slot_name, set())
        if value not in (None, "")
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

    raise ValueError("A translation response is required for Slot F1.")
