"""Restrict resources to explicitly requested, evidence-backed roles."""

import json
import re

from .ontology import extract_ontology_mentions


OUTPUT_VERB = re.compile(r"\b(?:return|report|name|give|specify|include)\b", re.I)
ROLES = {
    "gateway": r"\bgateway\b",
    "core": r"\b(?:core|mpls backbone)\b",
    "path": r"\bpath\b",
    "firewall": r"\bfirewall\b",
    "overlay": r"\boverlay\b",
    "destination": r"\b(?:data center|datacenter)\b",
    "ids": r"\b(?:ids|intrusion detection)\b",
}
# A closed resource list at the end of an explicit output instruction. Each
# tuple identifies the roles that one requested resource may satisfy.
SCOPES = (
    (r"two (?:named )?gateways", (("gateway",), ("gateway",))),
    (r"two paths or gateways (?:the policies name )?for protection and separation",
     (("path", "gateway"), ("path", "gateway"))),
    (r"(?:gateway and core|core and gateway) resources?", (("gateway",), ("core",))),
    (r"named core and gateway", (("core",), ("gateway",))),
    (r"standby path and gateway", (("path",), ("gateway",))),
    (r"destination and gateway", (("destination",), ("gateway",))),
    (r"public access gateway", (("gateway",),)),
    (r"firewall resource", (("firewall",),)),
    (r"core resource", (("core",),)),
    (r"ids resource", (("ids",),)),
    (r"named overlay", (("overlay",),)),
)


def resource_scope(question):
    tail = OUTPUT_VERB.split(question)[-1]
    if tail == question:
        return None
    for pattern, roles in SCOPES:
        match = re.search(rf"(?:^|,|\band\b|\bplus\b)\s*(?:the\s+)?({pattern})[.!?]?\s*$", tail, re.I)
        if match and not re.search(r"\bresources?\b", tail[:match.start()], re.I):
            return match[1], roles
    return None


def fit_roles(role_groups, unmatched):
    if not role_groups:
        return not unmatched
    return any(set(role_groups[0]) & roles and fit_roles(role_groups[1:], unmatched[:i] + unmatched[i + 1:])
               for i, roles in enumerate(unmatched))


def scope_response(question, raw, evidence, ontology):
    scope = resource_scope(question)
    if not scope:
        return raw, None
    phrase, requested = scope
    parsed = json.loads(raw)
    frame = parsed["intent_frame"]
    resources = frame["resources"]
    if len(resources) <= len(requested) or len(resources) != len(set(resources)):
        return raw, None
    allowed_roles = set().union(*requested)
    matched = {}
    for key in resources:
        entry = ontology.get(key, {})
        if entry.get("type") != "resource":
            return raw, None
        words = " ".join([key.replace("_", " "), entry.get("label", ""),
                          *entry.get("aliases", []), *entry.get("synonyms", [])])
        roles = {role for role in allowed_roles if re.search(ROLES[role], words, re.I)}
        if roles:
            matched[key] = roles
    if len(matched) != len(requested) or not fit_roles(requested, list(matched.values())):
        return raw, None

    chunks = {c["chunk_id"]: c for c in evidence.get("source_chunks", []) if c.get("chunk_id")}
    supported = {}
    for edge in evidence.get("reranked_hyperedges", []):
        members = set(edge.get("members", []))
        if len(members) < 3 or edge.get("is_auxiliary"):
            continue
        for chunk_id in edge.get("source_chunk_ids", []):
            chunk = chunks.get(chunk_id)
            if not chunk or not (members & matched.keys()):
                continue
            mentions = set(extract_ontology_mentions(chunk.get("text", ""), ontology))
            for key in matched.keys() & members & mentions:
                supported.setdefault(key, {"source_id": chunk.get("source_context_id"),
                                           "edge_id": edge.get("edge_id"), "chunk_id": chunk_id})
    if supported.keys() != matched.keys():
        return raw, None
    frame["resources"] = list(matched)
    return json.dumps(parsed, ensure_ascii=False), {
        "requested_resources": phrase, "before": resources, "after": list(matched), "evidence": supported,
    }
