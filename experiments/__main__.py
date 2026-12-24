"""Evaluate external artifacts, or run five methods with explicit online access."""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from hyperrag.__main__ import DEMO, ROOT, input_directory, load_knowledge, read_json
from .baselines import METHODS
from .metrics import construction, compare


def find(directory, *options):
    for name in options:
        path = directory / name
        if path.is_file():
            return read_json(path)
    raise ValueError(f"Missing {options[0]} in the external data directory.")


def external(path):
    if path.resolve().is_relative_to(ROOT):
        raise ValueError("Choose a directory outside the repository for private inputs and results.")
    return path


def main():
    logging.disable(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("construction", help="Compare source-level facts against separate references")
    audit.add_argument("--reference", required=True, type=Path)
    audit.add_argument("--predicted", type=Path, help="Optional JSON array of extracted source records")
    replay_cmd = commands.add_parser("replay", help="Refine saved raw Onto-HyperRAG replies offline, without scoring")
    replay_cmd.add_argument("--raw", type=Path, required=True, help="Original response JSON with evidence")
    replay_cmd.add_argument("--output", type=Path, required=True, help="New external JSON file")
    replay_cmd.add_argument("--intents", type=Path, default=ROOT / "datatest/intents.json")
    score = commands.add_parser("score", help="Score five sets of saved predictions without model calls")
    score.add_argument("--predictions", required=True, type=Path)
    score.add_argument("--samples", type=int, default=10000)
    score.add_argument("--seed", type=int, default=20261207)
    score.add_argument("--filter", choices=("term_gain", "none"), default="term_gain")
    online = commands.add_parser("run", help="Build indexes, translate intents and profile the five methods")
    online.add_argument("--online", action="store_true", required=True)
    online.add_argument("--output", required=True, type=Path, help="New external directory")
    online.add_argument("--intents", type=Path, help="Separate JSON array of id and question pairs")
    online.add_argument("--construction", choices=("annotations", "llm"), default="annotations")
    online.add_argument("--memory-repeats", type=int, default=3)
    online.add_argument("--threshold", type=float)
    args = parser.parse_args()
    try:
        data = input_directory(args.data)
        if args.command == "run":
            from .runner import run
            external(args.output)
            items = (read_json(args.intents) if args.intents is not None
                     else find(data, "intents.json", "model_inputs.json"))
            if args.intents is not None and (
                not isinstance(items, list) or not items or
                any(not isinstance(row, dict) or set(row) != {"id", "question"} for row in items)
            ):
                raise ValueError("Each --intents record must contain only id and question.")
            asyncio.run(run(args, data, items))
            print("Saved private predictions and operational measurements to the requested directory.")
            return
        contexts, ontology, schema = load_knowledge(data)
        if args.command == "replay":
            from .replay import replay
            destination = external(args.output)
            results = replay(read_json(external(args.raw)), read_json(args.intents), contexts, ontology)
            with destination.open("x", encoding="utf-8") as fp:
                json.dump(results, fp, indent=2, ensure_ascii=False, allow_nan=False)
            print(f"Refined {len(results)} responses without model calls or scoring.")
            return
        if args.command == "construction":
            ref_path = args.reference.resolve()
            if ref_path != DEMO / "reference" / "construction.json":
                external(ref_path)
            refs = read_json(ref_path)
            actual = read_json(external(args.predicted)) if args.predicted else contexts
            result = construction(actual, refs["records"] if isinstance(refs, dict) else refs, ontology, schema)
        else:
            questions = find(data, "reference/questions.json", "questions.json")
            directory = external(args.predictions)
            predictions = {m: read_json(directory / (m + ".json")) for m in METHODS}
            result = compare(questions, predictions, ontology, args.samples, args.seed,
                             filtered=args.filter == "term_gain")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    except Exception as exc:
        if args.command == "run":
            from openai import OpenAIError
            if isinstance(exc, OpenAIError):
                parser.exit(1, f"Provider request failed ({type(exc).__name__}).\n")
        raise


if __name__ == "__main__":
    main()
