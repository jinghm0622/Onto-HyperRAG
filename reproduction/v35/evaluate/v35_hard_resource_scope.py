"""Replay an output-scope check on saved V3.5 answers without model calls."""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate.v35_slot_uncertainty import COUNT_KEYS, SEED, SAMPLES, _draw_counts, _micro, analyze
from evaluate import v35_retrieved_properties as properties
from hyperrag.ontology import extract_ontology_mentions
from reproduce import run_v35_e2e as runner
from reproduce.run_intent_network_experiment import ROOT, load_json, sha256_file, write_json_atomic


ARCHIVE = ROOT / "outputs/v35_fig3_gpt55"
RUN = ROOT / "outputs/v35_e2e/gpt-5.5-none/policy_aware/strict_fields/constraint_vocabulary/annotations"
ONTO = "onto_hyperrag"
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


def checked_archive(name):
    manifest = dict(tuple(reversed(line.split(maxsplit=1))) for line in
                    (ARCHIVE / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if line)
    file = ARCHIVE / name
    if sha256_file(file) != manifest[name]:
        raise ValueError(f"Archive fingerprint mismatch: {name}")
    return file


def metric_counts(scored):
    return {key: scored["metrics"][key] for key in COUNT_KEYS}


def run(output, *, align_properties=False):
    _, contexts, ontology, _, _, refs, hashes = runner.snapshot()
    context_map = {row["id"]: row for row in contexts}
    verified = RUN / "verified_aligned/full/verified_onto_hyperrag.json"
    protocol = load_json(checked_archive("validation_protocol.json"))
    if hashes["gold_slot_triples.json"] != protocol["gold_sha256"]:
        raise ValueError("Mismatched reference snapshot")
    original = load_json(verified)
    if len(original) != len(refs) or {r["id"] for r in original} != refs.keys():
        raise ValueError("Missing or repeated translation records")
    scoped, revised, changes = {}, {}, {}
    # Finish the scope checks without passing any gold or per-intent scores to them.
    for row in original:
        retrieval = row["retrieval"]
        response, scope_audit = scope_response(row["question"], retrieval["response"], retrieval["evidence"], ontology)
        scoped[row["id"]] = {**row, "retrieval": {**retrieval, "response": response}}
        if align_properties:
            response, property_audit = properties.align_properties(
                row["question"], response, retrieval["evidence"], ontology, context_map,
            )
            audit = {"resource_scope": scope_audit, "properties": property_audit} if scope_audit or property_audit else None
        else:
            audit = scope_audit
        revised[row["id"]] = {**row, "retrieval": {**retrieval, "response": response}}
        if audit:
            changes[row["id"]] = audit

    counts = {method: {} for method in runner.uncertainty.METHODS}
    with checked_archive("slots_by_intent.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            counts[row["method"]][row["id"]] = {key: int(row[key]) for key in COUNT_KEYS}
    previous = counts[ONTO].copy()
    if any(metric_counts(runner.score_row(row, refs[row["id"]], ontology)) != previous[row["id"]] for row in original):
        raise ValueError("Saved outputs do not reproduce the archived V3.5 scores")
    counts[ONTO] = {key: metric_counts(runner.score_row(row, refs[key], ontology)) for key, row in revised.items()}
    hard_ids = sorted(key for key, ref in refs.items() if ref["complexity"] == "hard")
    stats = analyze(counts, refs)
    archived = load_json(checked_archive("verified_uncertainty.json"))

    paired = np.array([[[mapping[key][k] for k in COUNT_KEYS] for mapping in (counts[ONTO], previous)] for key in hard_ids])
    point, boot, _ = _draw_counts(paired, random.Random(SEED), np.random.default_rng(SEED + 1), SAMPLES)
    point_scores = _micro(point)
    change = 100 * (point_scores[0] - point_scores[1])
    differences = 100 * (_micro(boot[:, 0]) - _micro(boot[:, 1]))
    report = {
        "scope": "Exploratory offline replay on V3.5 development intents, with references used only for scoring.",
        "source_response_sha256": sha256_file(verified), "gold_sha256": protocol["gold_sha256"],
        "script_sha256": sha256_file(Path(__file__)), "model_calls": 0,
        "align_properties": align_properties,
        "bootstrap": stats["bootstrap"], "hard_before": archived["groups"]["hard"], "hard_after": stats["groups"]["hard"],
        "hard_improvement_vs_same_archived_outputs_pp": float(change),
        "hard_improvement_ci95_pp": np.quantile(differences, [.025, .975]).tolist(),
        "changed_intents_by_complexity": dict(Counter(refs[key]["complexity"] for key in changes)),
        "changes": changes,
    }
    stages = {"original": previous}
    if align_properties:
        stages["resource_scope"] = {key: metric_counts(runner.score_row(row, refs[key], ontology)) for key, row in scoped.items()}
        totals = {stage: np.array([[mapping[key][field] for field in COUNT_KEYS] for key in hard_ids]).sum(axis=0)
                  for stage, mapping in stages.items()}
        report["hard_scope_only"] = {"f1_pct": float(100 * _micro(totals["resource_scope"])),
                                     "tp_fp_fn": totals["resource_scope"].tolist()}
        report["property_code_sha256"] = sha256_file(Path(properties.__file__))
    stages.update(refined=counts[ONTO], hyperrag=counts["hyperrag"])
    output.mkdir(parents=True, exist_ok=False)
    write_json_atomic(output / "summary.json", report)
    with (output / "hard_per_intent.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "changed", *[f"{variant}_{key}" for variant in stages for key in COUNT_KEYS]])
        for key in hard_ids:
            writer.writerow([key, key in changes, *[mapping[key][field] for mapping in stages.values() for field in COUNT_KEYS]])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--align-properties", action="store_true")
    args = parser.parse_args()
    folder = "v35_hard_property_alignment" if args.align_properties else "v35_hard_resource_scope"
    result = run(args.output or ROOT / "outputs" / folder, align_properties=args.align_properties)
    for label in ("hard_before", "hard_after"):
        print(label, result[label]["systems"][ONTO], result[label]["differences"]["hyperrag"])
    print("Refined vs. original (pp):", result["hard_improvement_vs_same_archived_outputs_pp"], result["hard_improvement_ci95_pp"])
    print("Changes:", result["changed_intents_by_complexity"])
