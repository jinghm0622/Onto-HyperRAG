"""Conservative, source-bound verification of an Onto-HyperRAG translation.

The verifier has no access to the corpus, intent IDs, test references, model
credentials, or the evaluator. Only the supplied evidence is admissible.
"""

import json
import re
from collections import defaultdict

from .ontology import resolve_ontology_concept
from .policy_retrieval import explicit_services, missing_joint_services


_FIELDS = {"services": "service", "constraint_concepts": "constraint",
           "actions": "action", "resources": "resource", "conditions": "state"}
_METRICS = {
    "bandwidth": (r"bandwidth", {"qos_profile_bandwidth"}),
    "latency": (r"latency|delay", {"qos_profile_latency", "end_to_end_latency"}),
    "packet_loss_ratio": (r"packet[ -]loss(?: ratio| rate)?", {"packet_loss_ratio"}),
    "jitter": (r"jitter|delay variation", {"delay_variation"}),
    "availability": (r"availability|uptime", {"service_availability"}),
}
_QUALIFIERS = {
    "ultra_low_latency": ("latency", r"ultra[ -]low"),
    "high_availability": ("availability", r"(?:very )?high"),
    "low_jitter": ("jitter", r"(?:very )?low"),
    "low_packet_loss": ("packet_loss_ratio", r"(?:very )?low"),
}
_BOUND = re.compile(r"\d|[<>≤≥=]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
                    r"at least|at most|less than|more than|under|above|below|override|instead of)\b", re.I)
_POLICY = re.compile(r"\b(?:default|policy|policies|reference|profile|profiles|documented|table)\b", re.I)
_CONCEPT = re.compile(r"\b(?:concepts?|categories|class(?:es)?|labels?)\b", re.I)
_NEGATED = re.compile(r"\b(?:no|not|without|exclude|excluding|except|ignore|omit)\b", re.I)
_MULTI = re.compile(
    r"\b(?:both|each|all|every)(?: of (?:the )?(?:two|these))? (?:services?|flows?|profiles?|applications?)\b",
    re.I)
_EXPLICIT_TARGET = re.compile(
    r"\b(?:low|high|minimum|maximum|strict|greater|fewer|equal|different|override|custom|replace)\b", re.I)
_NUMERIC = r"\s*(<=|>=|<|>|=|≤|≥)\s*(\d+(?:\.\d+)?)\s*(Mbps|kbps|Gbps|ms|s|%)(?!\w)"


def _facts(question, evidence, ontology, services):
    """Bind each fact to a single scoped service, source and primary edge."""
    chunks = {c["chunk_id"]: c for c in evidence.get("source_chunks", []) if c.get("chunk_id")}
    requested = explicit_services(question, ontology)
    for edge in evidence.get("reranked_hyperedges", []):
        members = set(edge.get("members", []))
        if len(members) < 3 or edge.get("is_auxiliary"):
            continue
        if edge.get("source_grounding", {}).get("status") == "no_ontology_concept_mention":
            continue
        subjects = {v for v in members if ontology.get(v, {}).get("type") == "service"}
        for chunk_id in edge.get("source_chunk_ids", []):
            chunk = chunks.get(chunk_id)
            if not chunk or not chunk.get("text"):
                continue
            text = chunk["text"]
            missing = missing_joint_services(text, requested, ontology)
            proof = {"chunk_id": chunk_id, "source_id": chunk.get("source_context_id"),
                     "edge_id": edge.get("edge_id")}
            for service in sorted(subjects & services & requested):
                if missing:
                    yield service, None, None, proof, text
                    continue
                if len(subjects) != 1 or explicit_services(text, ontology) != {service}:
                    continue
                if (re.search(r"\b(?:if|unless|except|not|instead|whenever|provided that)\b", text, re.I)
                        or re.search(r"\bwhen\b(?! (?:the )?(?:user|intent|request) selects?\b)", text, re.I)):
                    continue
                for concept, (attribute, qualifier) in _QUALIFIERS.items():
                    if concept not in members or ontology.get(concept, {}).get("type") != "constraint":
                        continue
                    pattern = rf"\b({qualifier})\s+(?:{_METRICS[attribute][0]})\b"
                    for match in re.finditer(pattern, text, re.I):
                        yield service, attribute, match[1].lower().replace("-", " "), {
                            **proof, "concept": concept, "span": match[0]}, None
                if not re.search(r"\b(?:reference table|profile|default)\b", text, re.I):
                    continue
                for rel in edge.get("relation_assertions", []):
                    target = rel.get("target")
                    if (rel.get("relation") != "requiresMetric" or rel.get("source") != service
                            or target not in members or ontology.get(target, {}).get("type") != "metric"):
                        continue
                    for attr, (phrase, ids) in _METRICS.items():
                        if target not in ids:
                            continue
                        for match in re.finditer(rf"\b(?:{phrase})\b" + _NUMERIC, text):
                            op, number, unit = match.groups()
                            if unit not in {"bandwidth": {"Mbps", "kbps", "Gbps"}, "latency": {"ms", "s"},
                                            "jitter": {"ms", "s"}, "packet_loss_ratio": {"%"}}.get(attr, ()):
                                continue
                            value = {"op": {"≤": "<=", "≥": ">="}.get(op, op),
                                     "value": float(number) if "." in number else int(number), "unit": unit}
                            yield service, attr, value, {**proof, "metric": target, "span": match[0]}, None


def verify_translation(method, question, raw, evidence, ontology):
    """Return a separate final answer and audit trail. Baselines pass through byte-for-byte."""
    changes, warnings = [], []
    result = {"response": raw, "changes": changes, "warnings": warnings, "status": "bypassed"}
    if method != "onto_hyperrag":
        return result
    result["status"] = "invalid_frame"
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return result
    frame = data.get("intent_frame") if isinstance(data, dict) else None
    if (not isinstance(frame, dict) or not isinstance(frame.get("constraints"), dict)
            or set(frame) - set(_FIELDS) - {"constraints", "source", "destination"}
            or any(not isinstance(frame.get(k, [] if k == "conditions" else None), list)
                   or any(not isinstance(x, str) for x in frame.get(k, [])) for k in _FIELDS)):
        return result
    for field, kind in _FIELDS.items():
        for name in frame.get(field, []):
            canonical = resolve_ontology_concept(name, ontology)
            if ontology.get(canonical, {}).get("type") != kind:
                warnings.append({"reason": "unknown_or_wrong_type", "field": field, "value": name})
    services = {v for v in frame["services"] if ontology.get(v, {}).get("type") == "service"}
    constraints = frame["constraints"]
    for key in constraints:
        subject, _, attr = key.partition(".")
        if subject not in services or not attr:
            warnings.append({"reason": "unbound_attribute", "key": key})
    result["status"] = "checked"
    # Never replace an explicitly stated bound with a policy default. If the
    # override cannot be scoped reliably, abstain for the entire question.
    if (not services or not _POLICY.search(question) or _BOUND.search(question)
            or _NEGATED.search(question) or _EXPLICIT_TARGET.search(question)):
        result["status"] = "abstained"
        return result
    facts, excluded = defaultdict(list), []
    for service, attr, value, proof, blocked_text in _facts(question, evidence, ontology, services):
        if blocked_text:
            excluded.append((service, proof, blocked_text))
        else:
            facts[service, attr].append((value, proof))

    def log(reason, key, before, after, proof):
        changes.append({"reason": reason, "key": key, "before": before, "after": after, "proof": proof})

    for (service, attr), candidates in facts.items():
        if not re.search(rf"\b(?:{_METRICS[attr][0]})\b", question, re.I):
            continue
        if len(services) > 1 and (not _MULTI.search(question)
                                  or re.search(r"\b(?:respectively|whereas|but|only)\b", question, re.I)):
            continue
        value, proof = candidates[0]
        key = service + "." + attr
        if any(other != value for other, _ in candidates):
            warnings.append({"reason": "conflicting_sources", "key": key})
            continue
        concept = proof.get("concept")
        alias = service + "." + concept if concept else None
        if alias and alias in constraints and key in constraints:
            warnings.append({"reason": "ambiguous_attribute", "key": key})
            continue
        if alias and alias in constraints and key not in constraints:
            previous = constraints.pop(alias)
            constraints[key] = value
            log("concept_used_as_attribute", alias, previous, {key: value}, proof)
        elif key in constraints and constraints[key] != value:
            log("source_bound_correction", key, constraints[key], value, proof)
            constraints[key] = value
        elif (key not in constraints and "metric" in proof
              and re.search(r"\b(?:reference|profile|profiles|table)\b", question, re.I)):
            constraints[key] = value
            log("requested_profile_bound", key, None, value, proof)
        if (key in constraints and concept in frame["constraint_concepts"] and len(services) == 1
                and not _CONCEPT.search(question)):
            frame["constraint_concepts"].remove(concept)
            log("duplicate_target_concept", "constraint_concepts", concept, None, proof)

    # A conditional superlative must not be inferred from ordinary scheduling.
    for service, proof, text in excluded:
        for key, value in list(constraints.items()):
            if (not key.startswith(service + ".") or key.split(".")[-1].split("_")[-1] != "priority"
                    or not isinstance(value, str) or value.casefold() not in {"highest", "lowest"}):
                continue
            phrase = value.casefold() + " priority"
            if phrase not in text.casefold() or phrase in question.casefold():
                continue
            if not re.search(r"\bdefault\b", question, re.I):
                continue
            if any(phrase in c.get("text", "").casefold() and c.get("chunk_id") != proof["chunk_id"]
                   for c in evidence.get("source_chunks", [])):
                continue
            del constraints[key]
            log("missing_joint_service", key, value, None, proof)
    if changes:
        result.update(status="revised", response=json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return result
