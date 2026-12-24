import argparse
from contextlib import asynccontextmanager
import asyncio
import hashlib
import json
import os
import logging
from pathlib import Path
from tempfile import mkdtemp

from . import utils
from .evidence import prepare_translation_evidence, translate
from .index import build_rag, index_documents
from .models import model_functions

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "tests" / "fixtures"
KNOWLEDGE = ROOT / "knowledge"


def input_directory(path):
    directory = path.resolve()
    if directory not in (DEMO, KNOWLEDGE) and directory.is_relative_to(ROOT):
        raise ValueError("Use knowledge, tests/fixtures or an external knowledge directory. Pass questions separately with --intents.")
    return directory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_profile(directory):
    profile = read_json(ROOT / "config.json")
    if directory.resolve() == KNOWLEDGE:
        profile["deployment_defaults"]["cosine_threshold"] = profile["v35_cosine_threshold"]
    return profile


def load_knowledge(directory):
    paths = [
        ("contexts.json", "intent_network_contexts_master.json"),
        ("ontology.json", "intent_network_ontology.json"),
        ("schema.json", "intent_network_hyperedge_schema.json"),
    ]
    return [read_json(directory / (short if (directory / short).is_file() else original))
            for short, original in paths]


def runtime_config(profile):
    return {
        "emb_model": os.getenv("EMB_MODEL", profile["embedding_model"]),
        "emb_dim": int(os.getenv("EMB_DIM", profile["embedding_dimension"])),
        "emb_api_key": os.getenv("EMB_API_KEY"),
        "emb_base_url": os.getenv("EMB_BASE_URL"),
        "llm_model": os.getenv("LLM_MODEL", profile["chat_model"]),
        "llm_api_key": os.getenv("LLM_API_KEY"),
        "llm_base_url": os.getenv("LLM_BASE_URL"),
        "reasoning_effort": os.getenv("REASONING_EFFORT", profile["reasoning_effort"]),
    }


@asynccontextmanager
async def open_index(args):
    args.data = input_directory(args.data)
    if args.cache.resolve().is_relative_to(ROOT):
        raise ValueError("Use a cache directory outside the source tree.")
    profile = load_profile(args.data)
    settings = profile["deployment_defaults"]
    if args.threshold is not None:
        settings["cosine_threshold"] = args.threshold
    if not 0 <= settings["cosine_threshold"] <= 1:
        raise ValueError("Use a cosine threshold between 0 and 1.")
    if not args.online and (args.command == "translate" or args.construction == "llm"):
        raise ValueError("Translation and automatic extraction require --online.")
    runtime = runtime_config(profile) if args.online else {}
    if args.online:
        if not runtime["emb_api_key"] or not runtime["emb_base_url"]:
            raise ValueError("Set EMB_API_KEY and EMB_BASE_URL for online retrieval.")
        if args.construction == "llm" or args.command == "translate":
            if not runtime["llm_api_key"] or not runtime["llm_base_url"]:
                raise ValueError("Set LLM_API_KEY and LLM_BASE_URL for generation.")
        if utils.tiktoken is None:
            raise RuntimeError("Install tiktoken to use the online tokenizer.")
        utils.ENCODER = utils.tiktoken.encoding_for_model(settings["tokenizer"])
    else:
        # Keep the demo fully offline, even on machines without tokenizer caches.
        utils.tiktoken = None

    contexts, ontology, schema = load_knowledge(args.data)
    contract = {
        "construction": args.construction,
        "embedding_model": runtime.get("emb_model", "local_hash"),
        "embedding_dimension": runtime.get("emb_dim", settings["offline_embedding_dim"]),
        "chat_model": runtime.get("llm_model", profile["chat_model"]),
    }
    # Keep provider endpoints and credentials out of the on-disk metadata.
    key = hashlib.sha256(json.dumps([
        contexts, ontology, schema, contract, args.online, runtime.get("emb_base_url"),
        runtime.get("llm_base_url"), settings["chunk_tokens"], settings["chunk_overlap_tokens"],
        settings["tokenizer"],
    ], sort_keys=True).encode()).hexdigest()[:20]
    path = args.cache / key
    async with model_functions(runtime, settings, not args.online) as (chat, embed):
        if not path.is_dir():
            args.cache.mkdir(parents=True, exist_ok=True)
            tmp = Path(mkdtemp(prefix="building-", dir=args.cache))
            rag = build_rag(tmp, ontology, schema, profile, contract, chat, embed)
            graph = await index_documents(rag, contexts, ontology, args.construction)
            (tmp / "hypergraph.json").write_text(json.dumps(graph, indent=2), encoding="utf-8")
            tmp.rename(path)
        rag = build_rag(path, ontology, schema, profile, contract, chat, embed)
        yield rag, profile, path, contexts, ontology, schema, chat


async def run(args):
    async with open_index(args) as (rag, profile, path, contexts, ontology, schema, chat):
        settings = profile["deployment_defaults"]
        if args.command == "build":
            return {"index": str(path), "construction": args.construction}
        evidence = await prepare_translation_evidence(rag, args.intent, profile)
        if args.command == "retrieve":
            return evidence
        if not evidence["source_chunks"]:
            return {"status": "insufficient_evidence", "evidence": evidence}
        return await translate(args.intent, evidence, contexts, ontology, schema, chat, settings)


def main():
    logging.getLogger("nano-vectordb").setLevel(logging.WARNING)
    logging.getLogger("hyper_rag").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="knowledge, tests/fixtures or an external knowledge directory")
    parser.add_argument("--online", action="store_true", help="Enable external model calls")
    parser.add_argument("--construction", choices=("annotations", "llm"), default="annotations")
    parser.add_argument("--threshold", type=float, help="Override the cosine threshold")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "onto-hyperrag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Prepare the index without running a query")
    for name in ("retrieve", "translate"):
        commands.add_parser(name).add_argument("intent")
    args = parser.parse_args()
    try:
        result = asyncio.run(run(args))
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
    except Exception as error:
        if not args.online:
            raise
        from openai import OpenAIError
        if not isinstance(error, OpenAIError):
            raise
        parser.exit(1, f"Model request failed ({type(error).__name__}). Check provider settings.\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
