"""Run the Onto-HyperRAG verifier on saved pilot or formal outputs, with no API calls.

The source protocol and raw checkpoint files remain unchanged. Omitting this
stage gives the paired no-verifier ablation on exactly the same LLM replies.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

from hyperrag.intent_validation import verify_translation
from hyperrag.requirement_alignment import align_translation
from reproduce import run_v35_e2e as runner
from reproduce import run_v35_budget_pilot as pilot
from reproduce.run_intent_network_experiment import ROOT, load_json, sha256_file, write_json_atomic


ONTO = "onto_hyperrag"
DEFAULT = ROOT / "outputs/v35_budget_pilot/policy_aware/strict_fields/constraint_vocabulary/gpt-5.5"


def load_run(directory, profile, hashes):
    """Require a single coherent run, never concatenate pilot configurations."""
    pilot_file = directory / "predictions.json"
    pilot = pilot_file.is_file()
    manifest = (directory if pilot else directory.parent) / "protocol.json"
    protocol = load_json(manifest)
    if protocol["gold_sha256"] != hashes["gold_slot_triples.json"]:
        raise ValueError("Unexpected Gold fingerprint")
    if pilot:
        if protocol["source_sha256"] != profile["dataset_sha256"]:
            raise ValueError("The saved source snapshot differs from V3.5")
        trace_path = next((root / "local/retrieval.json" for root in directory.parents
                           if (root / "local/retrieval.json").is_file()), None)
        if not trace_path or sha256_file(trace_path) != protocol["trace_sha256"]:
            raise ValueError("Missing or mismatched retrieval trace")
        trace = load_json(trace_path)
        rows = load_json(pilot_file)
        if ONTO not in rows or not rows[ONTO] or set(rows) - set(runner.STAGES["full"]):
            raise ValueError("Missing Onto-HyperRAG pilot or unknown method")
        sample = {item["id"]: item["question"] for item in protocol["sample"]}
        for method, records in rows.items():
            for row in records:
                key = row["id"]
                if (sample.get(key) != row["question"]
                        or trace[method][key] != row["retrieval"]["evidence"]):
                    raise ValueError("Saved query or evidence differs from pilot protocol")
                saved = load_json(directory / "calls" / f"{method}_{key}.json")
                if (saved["id"] != key or saved["method"] != method or saved["model"] != protocol["model"]
                        or saved["status"] != "complete" or saved["raw"] != row["retrieval"]["response"]):
                    raise ValueError("Missing or mismatched raw pilot reply")
        files = [pilot_file]
        stage = "budget_pilot"
    else:
        stage = directory.name
        if stage not in runner.STAGES:
            raise ValueError("Expected an experiment stage folder or a budget pilot with predictions.json")
        if (protocol["index"]["dataset_sha256"] != profile["dataset_sha256"]
                or protocol["input_sha256"] != hashes["model_inputs.json"]
                or protocol["slot_schema"] != list(runner.FIVE_SLOT_TYPES)):
            raise ValueError("Expected the V3.5 source, question and five-field contracts")
        files = [directory / f"{method}.json" for method in runner.STAGES[stage]]
        rows = {path.stem: load_json(path) for path in files}
        checkpoint = directory.parent / ("pilot_records" if stage == "pilot" else "records")
        for method, records in rows.items():
            for row in records:
                saved = load_json(checkpoint / method / (row["id"] + ".json"))
                if (saved["method"] != method or saved["retrieval"] != row["retrieval"]
                        or saved["question"] != row["question"] or saved["id"] != row["id"]):
                    raise ValueError("Raw experiment checkpoint differs from scored input")
    return stage, rows, {str(path.relative_to(manifest.parent)): sha256_file(path)
                         for path in [manifest, *files]}


def verification_code(align_requirements):
    files = [
        "hyperrag/intent_validation.py", "hyperrag/policy_retrieval.py", "hyperrag/ontology.py",
        "reproduce/validate_v35_outputs.py", "reproduce/run_v35_e2e.py", "reproduce/run_v35_budget_pilot.py",
        "evaluate/evaluate_intent_transformation.py", "evaluate/v35_slot_uncertainty.py",
    ]
    if align_requirements:
        files.append("hyperrag/requirement_alignment.py")
    return {path: sha256_file(ROOT / path) for path in files}


def validate_row(row, method, ontology, *, align_requirements=False):
    """No reference fields or question IDs are passed into the verifier."""
    if row["method"] != method:
        raise ValueError("Method in the response differs from its group")
    retrieval = row["retrieval"]
    raw = retrieval["response"]
    if method != ONTO:
        return row
    if row.get("verification"):
        raise ValueError("Do not verify a derived response a second time")
    verifier = align_translation if align_requirements else verify_translation
    result = verifier(method, row["question"], raw, retrieval["evidence"], ontology)
    return {"id": row["id"], "question": row["question"], "method": method,
            "index_sha256": row.get("index_sha256"), "raw_response": raw,
            "retrieval": {**retrieval, "response": result.pop("response")},
            "verification": result}


def run(directory, output, *, align_requirements=False):
    profile, _, ontology, _, inputs, refs, hashes = runner.snapshot()
    directory, output = directory.resolve(), output.resolve()
    if output == directory or output in directory.parents or directory in output.parents:
        raise ValueError("Keep validation outputs separate from the original experiment")
    stage, rows, sources = load_run(directory, profile, hashes)
    if stage != "budget_pilot":
        expected = {r["id"]: r["question"] for r in runner.select_inputs(inputs, refs, stage)}
        if any({r["id"]: r["question"] for r in group} != expected for group in rows.values()):
            raise ValueError("Incomplete formal stage or mismatched question text")
    if any(len({item["id"] for item in group}) != len(group) for group in rows.values()):
        raise ValueError("Duplicate prediction ID")
    provenance = {
        "stage": stage, "source_files": sources, "gold_sha256": hashes["gold_slot_triples.json"],
        "verification_method": ONTO, "additional_model_calls": 0,
        "align_requirements": align_requirements, "code_sha256": verification_code(align_requirements),
    }
    marker = output / "validation_protocol.json"
    if output.exists() and any(output.iterdir()) and (not marker.exists() or load_json(marker) != provenance):
        raise ValueError("Choose an empty output folder for a different verification protocol")
    # Finish all transformations before scoring any of them.
    verified = {method: [validate_row(row, method, ontology, align_requirements=align_requirements)
                         for row in records]
                for method, records in rows.items()}
    before = [runner.score_row(r, refs[r["id"]], ontology) for r in rows[ONTO]]
    scored = {m: [runner.score_row(r, refs[r["id"]], ontology) for r in group]
              for m, group in verified.items() if group}
    for item in scored[ONTO]:
        if item["verification"]["changes"]:
            item["metrics"]["prediction_source"] = "ontology_verified_response"
    changes = Counter(c["reason"] for row in scored[ONTO] for c in row["verification"]["changes"])
    summary = {
        "stage": stage, "references_used_by_verifier": False, "extra_calls": 0,
        "align_requirements": align_requirements,
        "before": runner.summarize(before),
        "after": {m: runner.summarize(group) for m, group in scored.items()},
        "status": dict(Counter(row["verification"]["status"] for row in scored[ONTO])),
        "changes": dict(changes),
        "warnings": dict(Counter(w["reason"] for row in scored[ONTO] for w in row["verification"]["warnings"])),
        "same_inputs": len({frozenset(r["id"] for r in group) for group in rows.values()}) == 1,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(marker, provenance)
    write_json_atomic(output / "verified_onto_hyperrag.json", scored[ONTO])
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["intent", "method", "original_f1", "final_f1", "tp", "fp", "fn", "status"])
        for method, group in scored.items():
            for index, row in enumerate(group):
                score = row["metrics"]
                previous = before[index]["metrics"] if method == ONTO else score
                writer.writerow([row["id"], method, previous["slot_f1"], score["slot_f1"],
                                 score["slot_true_positives"], score["slot_false_positives"],
                                 score["slot_false_negatives"], row.get("verification", {}).get("status", "bypassed")])
    if stage == "full":
        # Paired sensitivity check, excluding the entire pre-existing diagnostic
        # sample from every method. These cases have already informed development.
        excluded = {r["id"] for r in pilot.sample(inputs, refs)}
        summary["excluding_budget_pilot"] = {
            "excluded_ids": sorted(excluded), "sampling_seed": pilot.SEED,
            "scope": "Sensitivity check only. Remaining intents are not a blind external test.",
            "before": runner.summarize([r for r in before if r["id"] not in excluded]),
            "after": {m: runner.summarize([r for r in group if r["id"] not in excluded])
                      for m, group in scored.items()},
        }
        by_id = {m: {r["id"]: r["metrics"] for r in group} for m, group in scored.items()}
        uncertainty = runner.uncertainty.analyze(by_id, refs)
        write_json_atomic(output / "verified_uncertainty.json", uncertainty)
        runner.uncertainty.write_csv(output / "verified_intervals.csv", uncertainty)
        runner.uncertainty.write_supplement(output / "verified_supplement.tex", uncertainty)
    write_json_atomic(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--align-requirements", action="store_true",
                        help="Add evidence-bound qualitative property and request-scope checks.")
    args = parser.parse_args()
    variant = "aligned" if args.align_requirements else "base"
    output = args.output or ROOT / "outputs/v35_ontology_validation_v2" / variant / "latest_pilot"
    result = run(args.input_dir, output, align_requirements=args.align_requirements)
    print(result["stage"], result["status"], result["changes"], output)
