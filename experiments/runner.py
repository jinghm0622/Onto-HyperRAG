"""Run all methods with shared inputs. Reference answers are only read by scoring."""

import gc
import json
import logging
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from hyperrag.__main__ import read_json, load_knowledge, load_profile, runtime_config, ROOT
from hyperrag.evidence import serialize_prompt, translation_instructions
from hyperrag.index import build_rag, index_documents
from hyperrag.models import model_functions
from hyperrag.refinement import refine_translation
from .baselines import METHODS, build_plain, retrieve
from .metrics import keyed


def save(path, obj):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2, allow_nan=False)


def index(kind, path, ontology, schema, profile, contract, chat, embed):
    if kind == "plain":
        return build_plain(path, profile["deployment_defaults"], contract, chat, embed)
    return build_rag(path, ontology, schema, profile, contract, chat, embed)


async def prepare(path, contexts, ontology, schema, profile, contract, chat, embed):
    indexes, cost = {}, {}
    for kind in ("plain", "onto"):
        folder = path / kind
        start = time.perf_counter()
        rag = index(kind, folder, ontology, schema, profile, contract, chat, embed)
        if kind == "plain":
            await rag.ainsert([{"id": c["id"], "text": c["text"]} for c in contexts])
            if (len(await rag.full_docs.all_keys()) != len(contexts)
                    or not await rag.chunk_entity_relation_hypergraph.get_all_hyperedges()):
                raise RuntimeError("The plain index is incomplete. Check the extraction endpoint.")
        else:
            await index_documents(rag, contexts, ontology, contract["construction"])
        cost[kind] = {"build_seconds": time.perf_counter() - start,
                      "disk_bytes": sum(p.stat().st_size for p in folder.iterdir() if p.is_file())}
        indexes[kind] = rag
    return indexes, cost


async def infer(method, item, rag, ontology, profile, chat, instructions, encoder, *, contexts):
    question = item["question"]
    start = time.perf_counter()
    evidence = await retrieve(method, rag, question, profile)
    retrieved = time.perf_counter()
    prompt = serialize_prompt(question, evidence)
    raw = await chat(prompt, system_prompt=instructions,
                     max_tokens=profile["deployment_defaults"]["generation_max_completion_tokens"])
    generated = time.perf_counter()
    if not raw or not raw.strip():
        raise ValueError("Empty model response")
    if method == "onto_hyperrag":
        response = refine_translation(question, raw, evidence, ontology, contexts)["response"]
    else:
        response = raw
    end = time.perf_counter()

    def tokens(text):
        return len(encoder.encode_ordinary(text))

    return {"method": method, "id": item["id"], "question": question,
            "retrieval": {"evidence": evidence, "response": response},
            "cost": {"retrieval_s": retrieved - start, "retrieval_generation_s": generated - start,
                     "end_to_end_s": end - start,
                     "input_tokens": tokens(instructions) + tokens(prompt),
                     "evidence_tokens": tokens(prompt) - tokens(serialize_prompt(question, {})),
                     "output_tokens": tokens(raw)}}


def load_memory(path, kind, data):
    """Load an existing index once, with no network calls, in a fresh process."""
    _, ontology, schema = load_knowledge(data)
    meta = read_json(path / "settings.json")
    async def unavailable(*args, **kwargs):
        raise RuntimeError("No inference during memory measurement")
    proc = psutil.Process()
    gc.collect()
    start = proc.memory_info().rss
    rag = index(kind, path / kind, ontology, schema, meta["profile"], meta["contract"],
                unavailable, unavailable)
    delta = proc.memory_info().rss - start
    if not rag:
        raise ValueError("Failed to load index")
    return delta / 2**20


def measure(path, data, repeats):
    result = {}
    for kind in ("plain", "onto"):
        values = []
        for _ in range(repeats):
            args = [sys.executable, "-m", "experiments.runner", str(path), kind, str(data)]
            text = subprocess.check_output(args, text=True, cwd=ROOT)
            values.append(float(text.strip().splitlines()[-1]))
        result[kind] = {"median_load_rss_delta_mib": statistics.median(values),
                        "load_repeats": repeats}
    return result


def summarize(rows):
    raw = [r["cost"] for r in rows]
    values = {"mean_" + key: statistics.mean(x[key] for x in raw) for key in raw[0]}
    values["p50_end_to_end_s"], values["p95_end_to_end_s"] = (
        np.percentile([x["end_to_end_s"] for x in raw], [50, 95]).tolist()
    )
    return values


async def run(args, data, items):
    import tiktoken
    from hyperrag import utils

    profile = load_profile(data)
    settings = profile["deployment_defaults"]
    if args.threshold is not None:
        settings["cosine_threshold"] = args.threshold
    if not 0 <= settings["cosine_threshold"] <= 1 or args.memory_repeats < 1:
        raise ValueError("Invalid threshold or number of memory repeats.")
    runtime = runtime_config(profile)
    if not all(runtime[k] for k in ("llm_api_key", "llm_base_url", "emb_api_key", "emb_base_url")):
        raise ValueError("Provide LLM_API_KEY, LLM_BASE_URL, EMB_API_KEY and EMB_BASE_URL.")
    contract = {"construction": args.construction, "embedding_dimension": runtime["emb_dim"],
                "embedding_model": runtime["emb_model"], "chat_model": runtime["llm_model"],
                "reasoning_effort": runtime["reasoning_effort"]}
    contexts, ontology, schema = load_knowledge(data)
    keyed(contexts)
    if not keyed(items):
        raise ValueError("No intents supplied.")
    instructions = translation_instructions(contexts, ontology, schema)
    encoder = tiktoken.get_encoding("o200k_base")
    utils.ENCODER = tiktoken.encoding_for_model(settings["tokenizer"])
    path = args.output.resolve()
    path.mkdir(parents=True, exist_ok=False)
    save(path / "settings.json", {"profile": profile, "contract": contract})
    async with model_functions(runtime, settings, False) as (chat, embed):
        indexes, costs = await prepare(path, contexts, ontology, schema, profile, contract, chat, embed)
        for k, value in measure(path, data.resolve(), args.memory_repeats).items():
            costs[k].update(value)
        report = {"indexes": costs, "methods": {}}
        for method in METHODS:
            rag = indexes["onto" if method == "onto_hyperrag" else "plain"]
            rows = [await infer(method, item, rag, ontology, profile, chat, instructions, encoder, contexts=contexts)
                    for item in items]
            save(path / (method + ".json"), rows)
            report["methods"][method] = summarize(rows)
        save(path / "operational.json", report)


if __name__ == "__main__":
    logging.disable(logging.INFO)
    print(load_memory(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])))
