"""Run Table III retrieval ablations. Default mode uses local vectors and no labels."""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from hyperrag.__main__ import ROOT, KNOWLEDGE, read_json
from experiments.__main__ import external
from . import retrieval_architecture as architecture, evidence_selection as selection
from .metrics import score
from .runner import run


PANELS = {"A": architecture.VARIANTS, "B": selection.VARIANTS}
ALL = tuple(dict.fromkeys(architecture.VARIANTS + selection.VARIANTS))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=str.upper, choices=["A", "B", "ALL"], default="ALL")
    parser.add_argument("--variant", choices=ALL, help="Run one named variant")
    parser.add_argument("--data", type=Path, default=KNOWLEDGE)
    parser.add_argument("--intents", type=Path, default=ROOT / "datatest/intents.json")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "onto-hyperrag")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--limit", type=int, help="First N intents for a smoke test")
    parser.add_argument("--online", action="store_true", help="Use the configured embedding API")
    parser.add_argument("--archive", type=Path, help="Original Hyper-RAG root with private V3.5 index and vectors")
    parser.add_argument("--k10", action="store_true", help="Panel A shared-query quota audit, 10 total seeds")
    parser.add_argument("--matched", action="store_true", help="Give single and pooled searches 2k seeds")
    parser.add_argument("--filter", choices=["none", "term_gain"], default="none")
    parser.add_argument("--references", type=Path, help="External intent references for scoring")
    parser.add_argument("--edge-references", type=Path, help="External source-scoped edge references")
    parser.add_argument("--output", type=Path, help="New external directory for JSON traces and summary")
    parser.set_defaults(command="ablation", construction="annotations")
    return parser, parser.parse_args()


def indexed(rows, key):
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return result


def main():
    logging.disable(logging.INFO)
    parser, args = arguments()
    variants = PANELS.get(args.panel, ALL)
    if args.variant:
        if args.variant not in variants:
            parser.error("This variant is outside the requested panel.")
        variants = (args.variant,)
    if args.matched and args.panel == "B":
        parser.error("--matched only changes the architecture controls.")
    if args.k10 and (args.panel != "A" or args.matched):
        parser.error("--k10 requires --panel A and replaces --matched.")
    if args.edge_references and not args.references:
        parser.error("--edge-references requires --references")
    try:
        if args.output and external(args.output).exists():
            raise ValueError("Choose a new output directory.")
        items = read_json(args.intents)
        if not items or any(set(q) != {"id", "question"} for q in items):
            raise ValueError("Provide nonempty id/question pairs without labels.")
        indexed(items, "id")
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        items = items[:args.limit]
        summary, traces = asyncio.run(run(args, variants, items))
        if args.references:
            refs = indexed(read_json(external(args.references)), "id")
            if any(refs[q["id"]]["question"] != q["question"] for q in items):
                raise ValueError("Question text and references differ.")
            edges = None
            if args.edge_references:
                records = read_json(external(args.edge_references))
                edges = indexed(records["records"] if isinstance(records, dict) else records, "intent_id")
            summary["metrics_percent"] = {v: score(rows, refs, edges) for v, rows in traces.items()}
        output = json.dumps(summary, indent=2, allow_nan=False)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
            for name, rows in traces.items():
                (args.output / (name + ".json")).write_text(json.dumps(rows, indent=2), encoding="utf8")
            (args.output / "summary.json").write_text(output, encoding="utf8")
        print(output)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
