"""Paired intent-level bootstrap for a Slot-F1 difference."""

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from evaluate.evaluate_intent_transformation import SLOT_SCHEMAS, evaluate_sample


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def rows_by_id(path):
    rows = load_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of per-intent rows in {path}")
    by_id = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        if not sample_id:
            raise ValueError(f"A row in {path} has no intent ID")
        if sample_id in by_id:
            raise ValueError(f"Duplicate intent ID {sample_id} in {path}")
        by_id[sample_id] = row
    return by_id


def micro_f1(items):
    tp = sum(item["slot_true_positives"] for item in items)
    fp = sum(item["slot_false_positives"] for item in items)
    fn = sum(item["slot_false_negatives"] for item in items)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def percentile(sorted_values, probability):
    if not sorted_values:
        raise ValueError("Cannot calculate a percentile from no bootstrap draws")
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onto-result", required=True)
    parser.add_argument("--baseline-result", required=True)
    parser.add_argument("--onto-name", default="Onto-HyperRAG")
    parser.add_argument("--baseline-name", default="HyperRAG")
    parser.add_argument("--dataset-dir", default="datasets/intent_network_v2_candidate")
    parser.add_argument("--slot-schema", choices=SLOT_SCHEMAS, default="six",
                        help="Use the same slot schema as the method-level Slot F1 evaluation.")
    parser.add_argument("--complexity", default="hard", choices=["easy", "medium", "hard"])
    parser.add_argument("--question-split", default="explicit", choices=["explicit", "vague", "all"])
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261207)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument(
        "--cluster-field",
        default=None,
        help="Optional question metadata field for paired cluster bootstrap, e.g. template_family_id.",
    )
    parser.add_argument(
        "--allow-full-explicit-results",
        action="store_true",
        help="Accept complete explicit-intent result files and select the requested complexity after checking all IDs.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.bootstrap_samples < 1:
        raise ValueError("--bootstrap-samples must be positive")
    if not 0 < args.confidence_level < 1:
        raise ValueError("--confidence-level must be between 0 and 1")

    dataset_dir = Path(args.dataset_dir)
    slot_types = SLOT_SCHEMAS[args.slot_schema]
    questions = load_json(dataset_dir / "questions.json")
    ontology = load_json(dataset_dir / "intent_network_ontology.json")
    gold_by_id = {str(question["id"]): question for question in questions}
    expected_ids = {
        sample_id
        for sample_id, question in gold_by_id.items()
        if str(question.get("complexity", "")).lower() == args.complexity
        and (
            args.question_split == "all"
            or question.get("input_specificity", "explicit") == args.question_split
        )
    }
    if not expected_ids:
        raise ValueError("No gold intents match the requested complexity and split")

    onto_rows = rows_by_id(args.onto_result)
    baseline_rows = rows_by_id(args.baseline_result)
    if args.allow_full_explicit_results:
        if args.question_split != "explicit":
            raise ValueError("--allow-full-explicit-results requires --question-split explicit")
        all_explicit_ids = {
            sample_id for sample_id, question in gold_by_id.items()
            if question.get("input_specificity", "explicit") == "explicit"
        }
        for name, rows in [(args.onto_name, onto_rows), (args.baseline_name, baseline_rows)]:
            if set(rows) != all_explicit_ids:
                raise ValueError(f"{name} does not contain exactly the full explicit split")
            for sample_id, row in rows.items():
                if row.get("question") != gold_by_id[sample_id].get("question"):
                    raise ValueError(f"Question text mismatch for {sample_id} in {name}")
        onto_rows = {sample_id: onto_rows[sample_id] for sample_id in expected_ids}
        baseline_rows = {sample_id: baseline_rows[sample_id] for sample_id in expected_ids}
    for name, rows in [(args.onto_name, onto_rows), (args.baseline_name, baseline_rows)]:
        if set(rows) != expected_ids:
            missing = sorted(expected_ids - set(rows))
            extra = sorted(set(rows) - expected_ids)
            raise ValueError(
                f"{name} intent IDs do not match the selected gold split; "
                f"missing={missing[:8]}, extra={extra[:8]}"
            )
        for sample_id, row in rows.items():
            if row.get("question") != gold_by_id[sample_id].get("question"):
                raise ValueError(
                    f"Question text for {sample_id} in {name} differs from the selected dataset snapshot"
                )

    sample_ids = sorted(expected_ids)
    per_method = {args.onto_name: [], args.baseline_name: []}
    for sample_id in sample_ids:
        gold = gold_by_id[sample_id]
        for name, rows in [(args.onto_name, onto_rows), (args.baseline_name, baseline_rows)]:
            row = rows[sample_id]
            sample = dict(gold)
            sample["retrieval"] = row.get("retrieval", {})
            item = evaluate_sample(sample, ontology, slot_types=slot_types)
            if item["prediction_source"] not in {"llm_response", "invalid_llm_response"}:
                raise ValueError(
                    f"{name} output for {sample_id} is not an end-to-end LLM response "
                    f"(source={item['prediction_source']})"
                )
            per_method[name].append(item)

    point = {
        name: micro_f1(items) for name, items in per_method.items()
    }
    delta = point[args.onto_name]["f1"] - point[args.baseline_name]["f1"]

    rng = random.Random(args.bootstrap_seed)
    draws = []
    items_by_id = {
        args.onto_name: dict(zip(sample_ids, per_method[args.onto_name])),
        args.baseline_name: dict(zip(sample_ids, per_method[args.baseline_name])),
    }
    clusters = None
    if args.cluster_field:
        cluster_members = defaultdict(list)
        for sample_id in sample_ids:
            cluster_value = gold_by_id[sample_id].get(args.cluster_field)
            cluster_key = (
                str(cluster_value).strip()
                if cluster_value not in (None, "")
                else sample_id
            )
            cluster_members[cluster_key].append(sample_id)
        clusters = {key: cluster_members[key] for key in sorted(cluster_members)}
        n_resampling_units = len(clusters)
        if not n_resampling_units:
            raise ValueError("No bootstrap clusters were found.")
    else:
        n_resampling_units = len(sample_ids)

    for _ in range(args.bootstrap_samples):
        if clusters is None:
            indices = [rng.randrange(n_resampling_units) for _ in range(n_resampling_units)]
            sampled_ids = [sample_ids[index] for index in indices]
        else:
            sampled_clusters = [
                rng.choice(tuple(clusters)) for _ in range(n_resampling_units)
            ]
            sampled_ids = [
                sample_id
                for cluster in sampled_clusters
                for sample_id in clusters[cluster]
            ]
        onto_draw = [items_by_id[args.onto_name][sample_id] for sample_id in sampled_ids]
        baseline_draw = [items_by_id[args.baseline_name][sample_id] for sample_id in sampled_ids]
        draws.append(micro_f1(onto_draw)["f1"] - micro_f1(baseline_draw)["f1"])
    draws.sort()
    alpha = (1 - args.confidence_level) / 2
    lower = percentile(draws, alpha)
    upper = percentile(draws, 1 - alpha)

    output = {
        "schema_version": "onto-hyperrag.paired-slot-f1-bootstrap.v1",
        "metric": "micro Slot-F1 over exact (intent ID, slot type, canonical value) triples",
        "dataset_fingerprint_sha256": hashlib.sha256(
            (dataset_dir / "questions.json").read_bytes()
            + (dataset_dir / "intent_network_ontology.json").read_bytes()
        ).hexdigest(),
        "bootstrap_unit": args.cluster_field or "intent",
        "bootstrap_cluster_count": len(clusters) if clusters is not None else None,
        "paired_resampling": True,
        "complexity": args.complexity,
        "question_split": args.question_split,
        "n_intents": len(sample_ids),
        "intent_ids": sample_ids,
        "slot_schema_mode": args.slot_schema,
        "slot_schema": list(slot_types),
        "gold_slot_count": sum(
            sum(item["gold_slot_counts"].values())
            for item in per_method[args.onto_name]
        ),
        "gold_slot_counts_by_type": {
            slot_type: sum(
                item["gold_slot_counts"][slot_type]
                for item in per_method[args.onto_name]
            )
            for slot_type in slot_types
        },
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
        "confidence_level": args.confidence_level,
        "systems": {
            args.onto_name: point[args.onto_name],
            args.baseline_name: point[args.baseline_name],
        },
        "difference": {
            "definition": f"{args.onto_name} minus {args.baseline_name}",
            "estimate": delta,
            "estimate_percentage_points": 100 * delta,
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_lower_percentage_points": 100 * lower,
            "ci_upper_percentage_points": 100 * upper,
        },
        "interpretation_note": (
            "The interval describes uncertainty across the sampled intents; it does not account "
            "for annotation error or model-run variability."
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"Saved paired bootstrap result to {output_path}")


if __name__ == "__main__":
    main()
