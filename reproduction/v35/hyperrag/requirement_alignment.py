"""Optional, evidence-bound qualitative requirement alignment after generation.

Rules describe output roles, never service-specific answers. Only an explicit
request, a typed primary edge and a span of its own retrieved source can
license a change. Neither the full corpus nor the evaluation data are inputs.
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass

from .intent_validation import verify_translation
from .policy_retrieval import explicit_services


@dataclass(frozen=True)
class Property:
    name: str
    request: str
    context: str
    anchors: tuple
    span: str
    value: object
    aliases: tuple = ()
    # A categorical concept may express the same target as the property.
    concept: str = ""


_SITE = r"(?:the |a |an )?(?:nearby |local |factory |on-site )?edge(?: site| node)?"
_LOCATION = r"where|placement|location|host(?:ing|ed)?|run(?:s|ning)?"
_ISOLATION = r"isolation|separation|isolat(?:e|ed)|separat(?:e|ed)"
_PROPERTIES = (
    Property("inference_placement", r"inference", _LOCATION, ("edge_site",),
             rf"inference\b[^.;!?]{{0,80}}?\b(?:hosted|run|placed|deployed) (?:at|on) {_SITE}",
             "edge", ("inference_location", "inference_site")),
    Property("broker_placement", r"broker", _LOCATION, ("edge_site",),
             rf"(?:placing |hosting )?(?:the )?(?:command )?broker (?:is )?(?:placed |hosted )?(?:at|on) {_SITE}",
             "edge", ("broker_location", "broker_site")),
    Property("aggregation_location", r"aggregation|aggregate", _LOCATION, ("edge_site",),
             rf"edge aggregation|aggregat(?:ion|e) (?:at|on) {_SITE}",
             "edge", ("aggregation_placement", "aggregation_site")),
    Property("sessions", r"sessions?", r"encrypt(?:ion|ed)?", ("encrypted_telemetry_session",),
             r"encrypted sessions?|sessions? (?:must |should )?(?:be |remain )?encrypted",
             "encrypted", ("session_security", "session_encryption"), "encrypted_telemetry_session"),
    Property("enterprise_separation", _ISOLATION, r"enterprise", ("security_isolation",),
             r"(?:isolated|separated) from (?:the )?enterprise (?:user )?(?:subnets?|users?|networks?)",
             True, ("enterprise_isolation",), "security_isolation"),
    Property("public_broadband_separation", _ISOLATION, r"public broadband", ("security_isolation",),
             r"(?:isolated|separated) from public broadband", True,
             ("public_broadband_isolation",), "security_isolation"),
    Property("scanning_replay_inspection", r"inspection|monitoring", r"replay|scanning",
             ("ids_service", "anomaly_detection"),
             r"(?:should|must) (?:inspect|monitor) for (?:scanning (?:or|and) replay|replay (?:or|and) scanning)",
             "required", ("replay_inspection", "replay_monitoring")),
)
_REQUEST = re.compile(r"\b(?:return|give|list|report|specify|name|provide|identify)\s+([^.!?]+)[.!?]?\s*$", re.I)
_BLOCK = r"without|never|not|no|exclude|except|ignore|override|instead|optional|alternative|either|unless"
_KEEP_CONCEPT = r"concepts?|labels?|categories|classes"
_PLACEMENT = {"inference_placement", "broker_placement", "aggregation_location"}
_TYPES = {
    "edge_site": "resource", "ids_service": "resource", "anomaly_detection": "action",
    "security_isolation": "constraint", "encrypted_telemetry_session": "constraint",
}


def _has(pattern, text):
    return bool(re.search(rf"\b(?:{pattern})\b", text, re.I))


def alignment_ontology(ontology):
    """Local surface forms for checking service identity, never writes the index."""
    expanded = dict(ontology)
    for name, entry in ontology.items():
        if entry.get("type") != "service":
            continue
        aliases = list(entry.get("aliases") or [])
        for label in [*aliases, *(entry.get("synonyms") or [])]:
            if re.search(r"\b(?:session|call|flow|meeting|camera|stream|service)$", label, re.I):
                aliases.append(label + "s")
        expanded[name] = {**entry, "aliases": aliases}
    return expanded


def _policy_request(question):
    """Resolve QoS ellipsis while leaving user-supplied bounds and overrides intact."""
    if not _has("profile|reference|table", question):
        return question
    # A count of endpoints is not a bound. Preserve numbers in all other contexts.
    text = re.sub(r"\b(between|across|connecting) (?:two|three|four|five|six|seven|eight|nine|ten|\d+) "
                  r"((?:teaching |meeting |conference |branch )?(?:rooms|sites|offices|endpoints))\b",
                  r"\1 multiple \2", question, flags=re.I)
    if not _has(r"signal|optical|power|insertion|audio|attenuation|frame|path[ -]loss", text):
        text = re.sub(r"\b(delay|latency|bandwidth|jitter) and loss "
                      r"(limits?|bounds?|constraints?|targets?|caps?)\b",
                      r"\1 and packet loss \2", text, flags=re.I)
    return text


def _sources(service, evidence, ontology):
    """A text hit or an edge from another service is insufficient."""
    chunks = defaultdict(list)
    for chunk in evidence.get("source_chunks", []):
        chunks[chunk.get("chunk_id")].append(chunk)
    for edge in evidence.get("reranked_hyperedges", []):
        members = set(edge.get("members", []))
        if (not edge.get("edge_id") or edge.get("is_auxiliary") or len(members) < 3
                or edge.get("source_grounding", {}).get("status") == "no_ontology_concept_mention"
                or {v for v in members if ontology.get(v, {}).get("type") == "service"} != {service}):
            continue
        for cid in edge.get("source_chunk_ids", []):
            if not cid or len(chunks[cid]) != 1:
                continue
            chunk, = chunks[cid]
            text = chunk.get("text", "")
            if not text or not chunk.get("source_context_id") or explicit_services(text, ontology) - {service}:
                continue
            yield members, text, {"edge_id": edge["edge_id"], "chunk_id": cid,
                                  "source_id": chunk["source_context_id"]}


def _support(rule, sources, question, ontology):
    """Accept an anchored phrase, declining conditional or conflicting evidence."""
    found = None
    for members, text, proof in sources:
        if rule.name in _PLACEMENT and _has(rule.request, text) and _has(
                r"(?:placed|hosted|deployed|run|running) (?:at|on|in) (?:the |a )?(?:central|regional|cloud|core)"
                r"|(?:cloud|central|regional|core) aggregation", text):
            return None, "conflicting_placement"
        if not all(c in members and ontology.get(c, {}).get("type") == _TYPES[c]
                   for c in rule.anchors):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            match = re.search(rf"\b(?:{rule.span})\b", sentence, re.I)
            if not match:
                continue
            # A negative purpose clause after a placement is not a negated placement.
            if _has(_BLOCK + r"|if|may|could|might", sentence.split(" so that ")[0]):
                return None, "ambiguous_source"
            condition = re.split(r",\s*especially when\b", sentence, flags=re.I)[0]
            if _has(r"when|whenever", condition):
                if rule.name != "scanning_replay_inspection" or not all(
                        _has(r"shared access", s) for s in (sentence, question)):
                    return None, "unresolved_condition"
            found = {**proof, "span": match[0], "anchors": list(rule.anchors)}
    return found, None


def _compatible(value, target, question):
    """Only collapse equivalent labels. Never edit a number, unit or bound."""
    if isinstance(value, bool):
        return value is target
    if not isinstance(value, str):
        return False
    label = re.sub(r"[-_ ]+", " ", value.strip().casefold())
    if target == "edge":
        return bool(re.fullmatch(_SITE, label))
    if target == "encrypted" and _has("public access", question):
        return label in {"encrypted", "encrypted on public access", "encrypted over public access"}
    return label == str(target).casefold()


def _project(frame, service, request, sources, ontology, applied, log):
    """De-duplicate resources/concepts and scope only closed placement requests."""
    constraints = frame["constraints"]
    for key, value in list(constraints.items()):
        if not key.startswith(service + "."):
            continue
        attr = key.partition(".")[2]
        for members, text, proof in sources:
            if (value is True and attr in frame["constraint_concepts"] and attr in members
                    and ontology.get(attr, {}).get("type") == "constraint"
                    and not _has(r"boolean|flag", request)):
                match = re.search(r"\b" + re.escape(attr).replace("_", "[ -]") + r"\b", text, re.I)
                if not match:
                    continue
                del constraints[key]
                log("duplicate_concept_flag", key, True, None, {**proof, "span": match[0]})
                break
            if (isinstance(value, str) and value in frame["resources"] and value in members
                    and ontology.get(value, {}).get("type") == "resource"
                    and attr in {"destination", "gateway", "summary_destination", "site", "resource"}
                    and _has(attr.split("_")[-1], request)
                    and _has(value.replace("_", "[ -]").replace("datacenter", "data[ -]?center"), text)):
                del constraints[key]
                log("duplicate_resource_role", key, value, None, {**proof, "span": text})
                break

    if not (applied.keys() & _PLACEMENT):
        return
    # Only a closed location question can rule out actions and non-site resources.
    # Generic "and other requirements", named actions, paths, etc. stay untouched.
    subject = r"(?:the |its )?(?:inference|aggregation|(?:command )?broker)"
    place = rf"(?:where {subject} (?:must|should) (?:run|be hosted)|{subject} (?:location|placement))"
    # An additional named concept is allowed only when it is already represented.
    other = [x.replace("_", " ") for x in frame["constraint_concepts"]
             if ontology.get(x, {}).get("type") == "constraint"]
    closed = request
    for label in other:
        phrase = re.escape(label)
        if label.endswith(" path"):
            phrase = re.escape(label[:-5]) + r" (?:path|requirement)"
        closed = re.sub(rf"^(?:the )?{phrase} and ", "", closed, flags=re.I)
    if re.fullmatch(place, closed, re.I):
        for field, kind in (("actions", "action"), ("resources", "resource")):
            for item in list(frame[field]):
                if item == "edge_site" or ontology.get(item, {}).get("type") != kind:
                    continue
                for members, text, proof in sources:
                    if item in members:
                        frame[field].remove(item)
                        log("outside_location_request", field, item, None,
                            {**proof, "span": text, "request": request})
                        break


def align_translation(method, question, raw, evidence, ontology):
    """Run the original verifier, followed by optional single-service alignment."""
    if method != "onto_hyperrag":
        return verify_translation(method, question, raw, evidence, ontology)
    ontology = alignment_ontology(ontology)
    result = verify_translation(method, _policy_request(question), raw, evidence, ontology)
    if result["status"] in {"bypassed", "invalid_frame"}:
        return result
    data = json.loads(result["response"])
    frame = data["intent_frame"]
    match = _REQUEST.search(question)
    if (not match or len(frame["services"]) != 1 or _has(_BLOCK, question)
            or set(frame["services"]) != explicit_services(question, ontology)):
        return result
    service, = frame["services"]
    request = match[1]
    sources = list(_sources(service, evidence, ontology))
    if not sources:
        return result
    constraints = frame["constraints"]
    applied = {}

    def log(reason, key, before, after, proof):
        result["changes"].append({"reason": reason, "key": key, "before": before,
                                  "after": after, "proof": proof})

    for rule in _PROPERTIES:
        scope = request if rule.name in _PLACEMENT else question
        if not _has(rule.request, request) or not _has(rule.context, scope):
            continue
        if rule.name in _PLACEMENT and _has(r"cloud|centralized|centralised|core|regional", question):
            if not _has(r"edge", question) or _has(r"(?:at|in|on) (?:the )?(?:cloud|core|regional)", question):
                continue
        if rule.concept and _has(_KEEP_CONCEPT, request) and not _has(r"conditions?|values?", request):
            continue
        key = service + "." + rule.name
        proof, error = _support(rule, sources, question, ontology)
        if error:
            result["warnings"].append({"reason": error, "key": key})
        if not proof:
            continue
        variants = [service + "." + a for a in (rule.name, *rule.aliases)
                    if service + "." + a in constraints]
        if len(variants) > 1 or (variants and not _compatible(constraints[variants[0]], rule.value, question)):
            result["warnings"].append({"reason": "ambiguous_property", "key": key})
            continue
        applied[rule.name] = proof
        if not variants:
            constraints[key] = rule.value
            log("requested_property", key, None, rule.value, proof)
        elif variants[0] != key or constraints[key] != rule.value:
            previous = constraints.pop(variants[0])
            constraints[key] = rule.value
            log("canonical_property", variants[0], previous, {key: rule.value}, proof)
        if (rule.concept and rule.concept in frame["constraint_concepts"] and _has(r"conditions?|values?", request)
                and not _has(_KEEP_CONCEPT, request)):
            frame["constraint_concepts"].remove(rule.concept)
            log("duplicate_property_concept", "constraint_concepts", rule.concept, None, proof)
    if applied:
        _project(frame, service, request, sources, ontology, applied, log)
    if (_has(r"summary|summaries", request) and _has(r"summary|summaries", question)
            and service + ".core_feed" not in constraints
            and not any(_has("summary only|only summar(?:ies|y)", t) for _, t, _ in sources)):
        result["warnings"].append({"reason": "summary_exclusivity_unverified", "key": service + ".core_feed"})
    if result["changes"]:
        result.update(status="revised", response=json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return result
