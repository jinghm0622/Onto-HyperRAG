"""Query-side ontology hints and applicability checks for policy retrieval.

No intent IDs, reference frames, or model answers are used here. Hints are
search terms: asking about delay does not imply any particular delay target.
"""

import math
import re
from collections import Counter

from .ontology import extract_ontology_concepts


# Only resolve an expression when the corresponding typed ID exists.
_CUES = {
    "metric": {
        "end_to_end_latency": r"latency|delay(?![\s-]+variation)",
        "delay_variation": r"jitter|delay variation",
        "service_availability": r"availability|uptime",
        "packet_loss_ratio": r"packet loss(?: rate| ratio)?",
    },
    "action": {
        "priority_scheduling": r"prioriti[sz](?:e|es|ing|ation)|priority (?:actions?|scheduling|queues?|treatment)",
        "bandwidth_reservation": r"reserv(?:e|ing|ed) (?:bandwidth|capacity)|(?:capacity|bandwidth) reservations?|reservation actions?",
        "path_protection": r"path protection|protection actions?|protect(?:ed|ing)? (?:paths?|routes?)",
        "traffic_steering": r"steer(?:ing)? (?:the )?(?:traffic|flows?)|traffic steering",
        "load_balancing": r"balanc(?:e|ing) (?:the )?(?:traffic|load)|load balancing",
    },
    "service": {
        "ar_vr_training_service": r"(?:ar/vr|immersive|xr) training",
        "smart_metering_service": r"smart meters?",
        "security_camera_service": r"(?:security|surveillance) cameras?|camera (?:streams?|feeds?|analytics)",
        "branch_office_service": r"branch(?:es)?(?: offices?)?",
        "video_conference_service": r"video meetings?|video conferences?|saas (?:meeting|video) platforms?",
        "voice_communication_service": r"voice calls?",
        "video_communication_service": r"video calls?",
        "industrial_control_service": r"industrial automation|factory automation",
        "iot_telemetry_service": r"iot (?:sensors?|devices?|reports?|measurements?)|sensor reports?",
        "disaster_recovery_replication_service": r"(?:bulk|storage|data center) replication|replication jobs?",
        "emergency_dispatch_service": r"emergency dispatch|dispatch (?:voice|traffic|signaling)",
        "uav_video_backhaul_service": r"(?:uav|drone) video(?: backhaul)?",
    },
}
_PATTERNS = [
    (kind, key, re.compile(r"\b(?:" + pattern + r")\b", re.I))
    for kind, expressions in _CUES.items() for key, pattern in expressions.items()
]
_JOINT = re.compile(r"^\s*(?:if|when|whenever|provided that)\s+([^,.;\n]+),", re.I)
_SHARED = re.compile(r"\b(?:shar(?:e|es|ing)|coexist(?:s|ing)?|alongside|together with)\b", re.I)
_ALTERNATIVE = re.compile(r"\b(?:or|either|unless|without|not|except)\b", re.I)


def query_hints(text, ontology):
    """Recognize requested fields without turning a metric into a target."""
    text = re.sub(r"[-_\s]+", " ", text)
    # Expand coordinated nouns, e.g. "monitoring and protection actions".
    text = re.sub(r"\b(\w+) and (\w+) actions?\b", r"\1 action and \2 action", text, flags=re.I)
    return {key for kind, key, pattern in _PATTERNS
            if ontology.get(key, {}).get("type") == kind and pattern.search(text)}


def explicit_services(text, ontology):
    concepts = set(extract_ontology_concepts(text, ontology)) | query_hints(text, ontology)
    return {key for key in concepts if ontology[key]["type"] == "service"}


def missing_joint_services(text, services, ontology):
    """Detect only conjunctive, shared-service antecedents, not mere co-occurrence."""
    match = _JOINT.match(text)
    if not services or not match:
        return set()
    antecedent = match.group(1)
    if not _SHARED.search(antecedent) or _ALTERNATIVE.search(antecedent):
        return set()
    required = explicit_services(antecedent, ontology)
    if len(required) < 2 or required.isdisjoint(services):
        return set()
    return required - services


def filter_joint_sources(query, units, edges, ontology):
    """Retain alternate provenance when a merged edge has other valid sources."""
    services = explicit_services(query, ontology)
    blocked = {}
    for unit in units:
        key = unit.get("storage_chunk_id")
        missing = missing_joint_services(unit.get("content", ""), services, ontology)
        if key and missing:
            blocked[key] = sorted(missing)
    if not blocked:
        return units, edges, blocked
    kept = []
    for edge in edges:
        sources = edge.get("source_chunk_ids", [])
        remaining = [key for key in sources if key not in blocked]
        if remaining or not sources:
            kept.append({**edge, "source_chunk_ids": remaining})
    return [unit for unit in units if unit.get("storage_chunk_id") not in blocked], kept, blocked


def text_relevance(query_tokens, candidates):
    """Reward discriminative words inside the existing two-channel candidate pool."""
    frequencies = Counter(token for row in candidates for token in row["tokens"])
    weights = {t: math.log((1 + len(candidates)) / (1 + frequencies[t]))
               for t in sorted(query_tokens) if frequencies[t]}
    for row in candidates:
        row["lexical"] = math.fsum(v for t, v in weights.items() if t in row["tokens"])
