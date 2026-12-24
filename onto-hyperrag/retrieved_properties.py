"""Align requested qualitative properties to the retrieved context metadata."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Property:
    cue: str
    aliases: tuple = ()
    equivalent: tuple = ()
    guard: str = ""
    # Only these roles can supplement a missing value. Others are normalization-only.
    allow_missing: bool = False


PROPERTIES = {
    "queue_isolation": Property(r"queue separation|queue isolation|keep (?:its|the) queues? separate", (), ("true", "required", "isolated", "separate"), allow_missing=True),
    "finance_guest_separation": Property(r"(?:finance|staff|employees?|sensitive users?)[^.]{0,80}(?:guest|wi-fi)|guest separation", ("finance_guest_isolation",), ("true", "required", "isolated", "separate")),
    "enterprise_separation": Property(r"enterprise[^.]{0,60}(?:separat|isolat)|(?:separat\w*|isolat\w*)[^.]{0,70}enterprise", ("enterprise_isolation",), ("true", "required", "isolated", "separate")),
    "public_broadband_separation": Property(r"(?:separat\w*|isolat\w*)[^.]{0,70}public (?:broadband|traffic)|public broadband separation", ("public_broadband_isolation",), ("true", "required", "isolated", "separate"), allow_missing=True),
    "session_continuity": Property(r"session continuity|(?:maintain|keep|preserv\w*|interrupt|tearing down)[^.]{0,50}(?:existing |application )?sessions|continuity condition", (), ("required", "maintained", "preserved"), r"wan|provider|failover|unstable|failur\w*"),
    "overlay": Property(r"overlay (?:and |encryption |security )?(?:conditions?|requirements?)|encrypted overlay|overlay sessions?", (), (), r"encrypt\w*|tunnel\w*", True),
    "sessions": Property(r"session (?:condition|security|encryption)|encrypt\w* (?:telemetry )?sessions?|sessions? (?:encrypted|encryption)", ("session_encryption", "session_security"), ("encrypted", "encrypted on public access", "encrypted over public access"), r"encrypt\w*", True),
    "core_feed": Property(r"summar\w*[^.]{0,65}(?:regional data center|core)|(?:regional data center|core)[^.]{0,65}summar\w*", ("wan_content", "summary_content"), ("summary only", "summaries only"), r"(?:raw[^.]{0,45}local|only local analytics[^.]{0,30}raw)", True),
    "scanning_replay_inspection": Property(r"replay (?:monitoring|inspection)|monitor\w*[^.]{0,35}replay", ("replay_monitoring", "replay_inspection"), ("inspect first", "required", "true"), r"shared access"),
    "bandwidth_floor": Property(r"(?:bandwidth|capacity)[- ]floor|floor (?:condition|requirement)", (), ("reserved", "maintained", "preserved"), r"bandwidth|capacity"),
    "egress": Property(r"nearest (?:branch )?egress|egress (?:condition|requirement)", ("egress_gateway",), ("nearest gateway", "nearest branch gateway", "nearest branch egress"), r"nearest", True),
    "broker_placement": Property(r"broker (?:placement|location)|(?:broker|command broker) local", ("broker_location", "broker_site"), ("edge", "edge site", "local edge"), r"local|edge", True),
}

OUTPUT = re.compile(r"\b(?:return|give|list|report|specify|name|include|identify)\b", re.I)
CONSTRAINT_REQUEST = re.compile(r"\b(?:requirements?|conditions?|targets?|bounds?|limits?|placement|location)\b", re.I)
OVERRIDE = re.compile(r"\b(?:override|instead of|replace|ignore|rather than|different from|except|unless)\b", re.I)


def normalize(value):
    if not isinstance(value, (str, bool)):
        return None
    return re.sub(r"[-_\s]+", " ", str(value).strip().casefold())


def facts_for_response(evidence, contexts, services, ontology):
    """Use only qualitative facts from returned passages linked to a typed edge."""
    chunks = {row["chunk_id"]: row for row in evidence.get("source_chunks", []) if row.get("chunk_id")}
    facts = defaultdict(dict)
    for edge in evidence.get("reranked_hyperedges", []):
        members = set(edge.get("members", ()))
        if edge.get("is_auxiliary") or len(members) < 3:
            continue
        if edge.get("source_grounding", {}).get("status") == "no_ontology_concept_mention":
            continue
        typed_services = {name for name in members if ontology.get(name, {}).get("type") == "service"}
        if len(typed_services) != 1 or not typed_services <= services:
            continue
        service, = typed_services
        for chunk_id in edge.get("source_chunk_ids", ()):
            chunk = chunks.get(chunk_id, {})
            source = contexts.get(chunk.get("source_context_id"))
            if source is None or source["text"].strip() != (chunk.get("text") or "").strip():
                continue
            for fact in source.get("constraints_structured", ()):
                attr = fact.get("attribute")
                if (attr not in PROPERTIES or fact.get("service") != service or fact.get("op") is not None
                        or fact.get("unit") or fact.get("source_context_id") != source["id"]):
                    continue
                value = fact.get("value")
                if normalize(value) is None:
                    continue
                facts[service, attr][normalize(value)] = {
                    "source_id": source["id"], "chunk_id": chunk_id,
                    "edge_id": edge.get("edge_id"), "value": value,
                }
    return facts


def align_properties(question, raw, evidence, ontology, contexts):
    tail = OUTPUT.split(question)[-1]
    if tail == question or OVERRIDE.search(question):
        return raw, []
    parsed = json.loads(raw)
    frame = parsed["intent_frame"]
    constraints = frame["constraints"]
    services = set(frame["services"])
    facts = facts_for_response(evidence, contexts, services, ontology)
    changes = []
    for (service, attribute), proofs in sorted(facts.items()):
        rule = PROPERTIES[attribute]
        if (len(proofs) != 1 or not re.search(rule.cue, question, re.I)
                or (rule.guard and not re.search(rule.guard, question, re.I))):
            continue
        normalized, evidence_ref = next(iter(proofs.items()))
        key = f"{service}.{attribute}"
        variants = {k: constraints[k] for k in (key, *(f"{service}.{a}" for a in rule.aliases)) if k in constraints}
        # Avoid applying an unscoped cue to multiple services with different policies.
        if len(services) > 1 and (not variants or sum(a == attribute for _, a in facts) > 1):
            continue
        if not variants and (not rule.allow_missing or not (CONSTRAINT_REQUEST.search(tail) or re.search(rule.cue, tail, re.I))):
            continue
        acceptable = {normalized, *(rule.equivalent if normalized in rule.equivalent else ())}
        if any(normalize(value) not in acceptable for value in variants.values()):
            continue
        value = evidence_ref["value"]
        if variants == {key: value}:
            continue
        for prior in variants:
            del constraints[prior]
        constraints[key] = value
        changes.append({"key": key, "before": variants, "after": value, "source": evidence_ref})
    return (json.dumps(parsed, ensure_ascii=False), changes) if changes else (raw, [])
