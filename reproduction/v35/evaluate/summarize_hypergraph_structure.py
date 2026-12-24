"""Summarize annotated hypergraph arity and incidence statistics.

This reports the curated dataset structure. It does not measure automatic LLM
extraction quality. Auxiliary pairwise projections are counted separately
from primary higher-order hyperedges.
"""

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from hyperrag.ontology_schema import validate_hyperedge


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "datasets" / "intent_network"


def load_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def members_from(edge):
    if isinstance(edge, dict):
        edge = edge.get("members") or edge.get("entity_set") or edge.get("id_set") or []
    return tuple(sorted({str(value).strip() for value in edge or [] if str(value).strip()}))


def summarize_sources(contexts, source_ids, ontology, schema):
    selected = [row for row in contexts if str(row.get("id", "")) in source_ids]
    concepts = set()
    primary_edges = set()
    primary_occurrences = []
    pairwise_edges = set()
    auxiliary_edges = set()
    invalid_primary = []
    typed_relation_assertion_count = 0
    invalid_typed_relation_assertion_count = 0
    temporal_observation_count = 0
    invalid_temporal_observation_count = 0
    min_arity = int(schema.get("hyperedge_rules", {}).get("min_primary_arity", 3))

    for row in selected:
        concepts.update(
            str(value).strip()
            for value in (row.get("concepts") or row.get("ontology_concepts") or [])
            if str(value).strip()
        )
        for edge in row.get("hyperedges") or row.get("ontology_hyperedges") or []:
            edge_members = members_from(edge)
            if not edge_members:
                continue
            is_auxiliary = bool(edge.get("is_auxiliary", False)) if isinstance(edge, dict) else False
            if is_auxiliary:
                auxiliary_edges.add(edge_members)
                continue
            if len(edge_members) >= min_arity:
                primary_edges.add(edge_members)
                primary_occurrences.append((str(row.get("id", "")), edge_members))
                validation = validate_hyperedge(edge, ontology, schema, primary=True)
                if isinstance(edge, dict):
                    typed_relation_assertion_count += len(
                        edge.get("relation_assertions") or []
                    ) + int(bool(edge.get("relation")))
                invalid_typed_relation_assertion_count += validation[
                    "invalid_relation_assertion_count"
                ]
                temporal_observation_count += validation[
                    "temporal_observation_count"
                ]
                invalid_temporal_observation_count += validation[
                    "invalid_temporal_observation_count"
                ]
                if not validation["valid"]:
                    invalid_primary.append(
                        {
                            "source_id": str(row.get("id", "")),
                            "members": list(edge_members),
                            "reasons": validation["reasons"],
                        }
                    )
            elif len(edge_members) == 2:
                pairwise_edges.add(edge_members)

    arities = [len(edge) for edge in primary_edges]
    histogram = Counter(arities)
    occurrence_histogram = Counter(len(edge) for _, edge in primary_occurrences)
    incidence_ones = sum(arities)
    node_count = len(concepts)
    edge_count = len(primary_edges)
    projected_pairs = {
        tuple(pair)
        for edge in primary_edges
        for pair in itertools.combinations(edge, 2)
    }
    return {
        "source_context_count": len(selected),
        "concept_node_count": node_count,
        "primary_hyperedge_count": edge_count,
        "source_scoped_primary_hyperedge_occurrences": len(primary_occurrences),
        "primary_arity_histogram": {
            str(arity): histogram[arity] for arity in sorted(histogram)
        },
        "source_scoped_primary_arity_histogram": {
            str(arity): occurrence_histogram[arity]
            for arity in sorted(occurrence_histogram)
        },
        "mean_primary_arity": round(sum(arities) / edge_count, 6) if edge_count else None,
        "mean_source_scoped_primary_arity": round(
            sum(len(edge) for _, edge in primary_occurrences) / len(primary_occurrences),
            6,
        ) if primary_occurrences else None,
        "fraction_primary_arity_ge_3": round(
            sum(arity >= 3 for arity in arities) / edge_count, 6
        ) if edge_count else None,
        "incidence_matrix": {
            "shape": [node_count, edge_count],
            "nonzero_entries": incidence_ones,
            "density": round(incidence_ones / (node_count * edge_count), 8)
            if node_count and edge_count else None,
        },
        "non_auxiliary_pairwise_edge_count": len(pairwise_edges),
        "auxiliary_pairwise_projection_count": len(auxiliary_edges),
        "unique_pair_projections_from_primary_hyperedges": len(projected_pairs),
        "serialized_relation_records_if_projected": edge_count + len(projected_pairs),
        "declared_primary_type_arity_validation": {
            "invalid_primary_hyperedge_count": len(invalid_primary),
            "invalid_primary_hyperedges": invalid_primary,
            "scope": "Checks canonical IDs, allowed concept types, minimum arity, required type groups, and any relation assertions that are present.",
        },
        "typed_relation_validation": {
            "status": "checked" if typed_relation_assertion_count else "not_evaluable",
            "assertion_count": typed_relation_assertion_count,
            "invalid_assertion_count": invalid_typed_relation_assertion_count,
            "reason": None if typed_relation_assertion_count else (
                "The curated source annotations contain no typed relation assertions; "
                "relation signatures therefore cannot be audited from this dataset."
            ),
        },
        "temporal_observation_validation": {
            "status": "checked" if temporal_observation_count else "not_evaluable",
            "observation_count": temporal_observation_count,
            "invalid_observation_count": invalid_temporal_observation_count,
            "reason": None if temporal_observation_count else (
                "The corpus contains no timestamped operational state observations; static standard paraphrases are not runtime events."
            ),
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--manifest-dir",
        default=None,
        help="Optional source-disjoint fold manifest directory; adds per-fold graph statistics.",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    contexts = load_json(dataset_dir / "intent_network_contexts_master.json")
    ontology = load_json(dataset_dir / "intent_network_ontology.json")
    schema = load_json(dataset_dir / "intent_network_hyperedge_schema.json")
    all_source_ids = {str(row["id"]) for row in contexts if row.get("id")}

    output = {
        "schema_version": "onto-hyperrag.hypergraph-structure-summary.v1",
        "scope": (
            "Curated dataset annotations. These structural counts do not measure "
            "automatic LLM extraction or ontology-alignment accuracy."
        ),
        "dataset": {
            "context_count": len(contexts),
            "ontology_concept_count": len(ontology),
            "schema_minimum_primary_arity": int(
                schema.get("hyperedge_rules", {}).get("min_primary_arity", 3)
            ),
        },
        "all_sources": summarize_sources(contexts, all_source_ids, ontology, schema),
        "folds": [],
    }

    if args.manifest_dir:
        manifest_dir = Path(args.manifest_dir)
        questions = load_json(dataset_dir / "questions.json")
        questions_by_id = {str(item.get("id")): item for item in questions}
        for manifest_path in sorted(manifest_dir.glob("fold_*.json")):
            manifest = load_json(manifest_path)
            graph_sources = set(manifest["hyperedge_context_ids"])
            heldout_sources = set(manifest.get("heldout_gold_context_ids", []))
            test_questions = [
                questions_by_id[question_id]
                for question_id in manifest["test_question_ids"]
                if question_id in questions_by_id
            ]
            gold_sources = {
                str(context_id)
                for item in test_questions
                for context_id in item.get("gold_context_ids", []) or []
            }
            output["folds"].append(
                {
                    "fold": manifest.get("fold"),
                    "test_question_count": len(manifest["test_question_ids"]),
                    "test_complexity_counts": manifest.get("test_complexity_counts", {}),
                    "gold_source_overlap_count": len(graph_sources & gold_sources),
                    "heldout_source_overlap_count": len(graph_sources & heldout_sources),
                    "graph": summarize_sources(contexts, graph_sources, ontology, schema),
                }
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved annotated hypergraph structure summary to {output_path}")


if __name__ == "__main__":
    main()
