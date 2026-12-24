"""Five common V3.5 queries per method. Offline by default, no paid indexing.

This diagnostic uses a source-only phrase graph and local hash embeddings.
It never reads or writes formal experiment checkpoints.
"""

import argparse
import asyncio
import hashlib
import json
import random
import re
import time
from pathlib import Path
from tempfile import mkdtemp

from openai import AsyncOpenAI, OpenAIError

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc, encode_string_by_tiktoken
from reproduce import run_v35_e2e as full
from reproduce.run_intent_network_experiment import (
    ROOT, _resolve_runtime_config, load_json, sha256_file, write_json_atomic,
)


OUT = ROOT / "outputs/v35_budget_pilot"
METHODS = ("direct_llm", "naive_rag", "graphrag", "hyperrag", "onto_hyperrag")
SEED = 20261216
LIMIT = 25
MAX_OUTPUT = 384
MAX_INPUT = 1300
DIM = 512
MODELS = ("gpt-5", "gpt-5-mini", "gpt-5-2025-08-07", "gpt-5.5")


def reasoning(model):
    return "none" if model == "gpt-5.5" else "minimal"


def sample(inputs, refs):
    rng = random.Random(SEED)
    return [item for level, n in (("easy", 1), ("medium", 2), ("hard", 2))
            for item in rng.sample([q for q in inputs if refs[q["id"]]["complexity"] == level], n)]


def phrase_documents(contexts, pairs):
    """Open-vocabulary phrases drafted from ID/text only. No V3.5 annotations."""
    facts = {}
    for suffix in ("a", "b"):
        part = load_json(OUT / "inputs" / f"plain_{suffix}.json")
        if set(facts).intersection(part):
            raise ValueError("Duplicate source in phrase graph")
        facts.update(part)
    if set(facts) != {c["id"] for c in contexts}:
        raise ValueError("Phrase graph must cover exactly the source corpus")
    docs = []
    for c in contexts:
        groups = facts[c["id"]]
        if not groups or any(len(set(g)) != len(g) or len(g) < 2 or
                             any(not isinstance(t, str) or not t.strip() for t in g) for g in groups):
            raise ValueError(f"Invalid phrase group in {c['id']}")
        edges = [[g[0], t] for g in groups for t in g[1:]] if pairs else groups
        docs.append({"id": c["id"], "text": c["text"], "hyperedges": edges,
                     "concepts": list(dict.fromkeys(t for g in groups for t in g))})
    return docs


async def plain_index(path, contexts, pairs, chat, embed):
    path.mkdir(parents=True, exist_ok=True)
    docs = phrase_documents(contexts, pairs)
    # Use the annotation loader with untyped literal phrases only. Turn it off
    # for querying. Neither this vocabulary nor the queries contain Gold data.
    phrases = {term: {"type": "concept"} for d in docs for term in d["concepts"]}
    rag = HyperRAG(working_dir=str(path), embedding_func=EmbeddingFunc(DIM, 8192, embed),
                   llm_model_func=chat, enable_llm_cache=False, ontology_enabled=True,
                   ontology=phrases, ontology_fact_source_mode="annotations",
                   pairwise_projection_enabled=False, keyword_extraction_mode="query_rule",
                   retrieval_evidence_budget=6, retrieval_compact_context=True,
                   addon_params={"skip_llm_summarization": True, "cosine_better_than_threshold": 0.2})
    await rag.ainsert(docs)
    rag.ontology_enabled = False
    rag.ontology = {}
    edges = await rag.chunk_entity_relation_hypergraph.get_all_hyperedges()
    if (len(await rag.full_docs.all_keys()) != len(contexts) or not edges
            or (pairs and any(len(e) != 2 for e in edges))
            or (not pairs and not any(len(e) >= 3 for e in edges))):
        raise ValueError("Incomplete local index or unexpected arity")
    return rag


def compact(evidence):
    """Send original retrieved text and graph memberships without storage metadata."""
    chunks = evidence.get("source_chunks", [])
    texts = [x.get("text") or x["content"] for x in chunks]
    edges = evidence.get("reranked_hyperedges", evidence.get("hyperedges", []))
    groups = [edge.get("members") or edge["entity_set"] for edge in edges]
    result = {"texts": texts} if texts else {}
    if groups:
        result["links"] = groups
    return result


def messages_for(item, evidence, instructions):
    prompt = json.dumps({"intent": item["question"], "evidence": compact(evidence)},
                        ensure_ascii=False, separators=(",", ":"))
    return [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}]


async def prepare(profile, contexts, ontology, schema, selected, *, root=None):
    folder = (root or OUT) / "local"
    folder.mkdir(parents=True, exist_ok=True)
    trace_path = folder / "retrieval.json"
    if trace_path.exists():
        return load_json(trace_path)
    trace = {}
    defaults = profile["deployment_defaults"]
    async with full.deploy.model_functions({}, defaults, offline=True) as (chat, embed):
        root = Path(mkdtemp(dir=folder, prefix="indexes-"))
        graph = await plain_index(root / "graph", contexts, True, chat, embed)
        hyper = await plain_index(root / "hyper", contexts, False, chat, embed)
        contract = dict(construction="annotations", embedding_dimension=DIM, chat_model=profile["chat_model"])
        onto = await full.get_index(root / "onto", True, profile, contexts, ontology, schema, contract, chat, embed)
        for method in METHODS:
            trace[method] = {}
            for item in selected:
                if method in ("onto_hyperrag", "direct_llm"):
                    pack = await full.retrieve(method, onto, item["question"], profile)
                else:
                    rag = graph if method == "graphrag" else hyper
                    raw = await rag.aquery(item["question"], QueryParam(
                        mode=full.MODES[method], only_need_context=True, return_type="json",
                        top_k=defaults["top_k_per_channel"],
                        max_token_for_text_unit=defaults["text_candidate_tokens_per_channel"]))
                    if not isinstance(raw, dict):
                        raw = {}
                    pack = {"source_chunks": raw.get("text_units", [])[:6],
                            "hyperedges": raw.get("hyperedges", [])[:10]}
                trace[method][item["id"]] = pack
        write_json_atomic(trace_path, trace)
    return trace


def make_tasks(selected, trace, instructions):
    tasks = []
    for item in selected:
        for method in METHODS:
            key = method + "_" + item["id"]
            evidence = trace[method][item["id"]]
            messages = messages_for(item, evidence, instructions)
            tokens = sum(len(encode_string_by_tiktoken(m["content"], "gpt-4o-mini")) for m in messages) + 12
            if tokens > MAX_INPUT:
                raise ValueError(f"{key} exceeds the prompt cap: {tokens}")
            tasks.append((key, method, item, evidence, messages, tokens))
    if len(tasks) != LIMIT or len({t[0] for t in tasks}) != LIMIT:
        raise ValueError("Expected exactly 25 distinct pilot cases")
    return tasks


def select_tasks(tasks, intent_id=None, method=None):
    """Limit generation without changing the shared sample or its protocol hash."""
    requested = [t for t in tasks if (intent_id is None or t[2]["id"] == intent_id)
                 and (method is None or t[1] == method)]
    if not requested:
        raise ValueError("Choose a method and ID from the original five-method pilot.")
    return requested


async def execute(tasks, model, folder, stop_after):
    for path in folder.parent.glob("*/calls/*.json"):
        if path.parent.parent != folder and load_json(path)["status"] != "failed":
            raise RuntimeError("A different pilot model has a saved or pending response. No more calls.")
    config = _resolve_runtime_config(argparse.Namespace(
        llm_model=model, llm_api_key=None, llm_base_url=None, emb_api_key=None,
        emb_base_url=None, emb_model=None, emb_dim=None))
    if not config.get("llm_api_key"):
        raise ValueError("No chat credentials configured")
    async with AsyncOpenAI(base_url=config["llm_base_url"], api_key=config["llm_api_key"],
                           timeout=150, max_retries=0) as client:
        for key, method, item, _, messages, _ in tasks[:stop_after]:
            path = folder / "calls" / (key + ".json")
            if path.exists():
                prev = load_json(path)
                if prev["status"] == "failed":
                    print("Skipping previous failure without retry:", key, flush=True)
                    continue
                if prev["status"] != "complete":
                    raise RuntimeError(f"Check the incomplete attempt at {path} before retrying")
                continue
            record = {"method": method, "id": item["id"], "model": model, "status": "pending"}
            path.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive reservation prevents concurrent or interrupted runs billing the same case twice.
            with path.open("x", encoding="utf-8") as handle:
                json.dump(record, handle)
            started = time.monotonic()
            try:
                answer = await client.chat.completions.create(
                    model=model, messages=messages, max_completion_tokens=MAX_OUTPUT,
                    reasoning_effort=reasoning(model), response_format={"type": "json_object"})
            except OpenAIError as exc:
                record.update(status="failed", failure=full.deploy.provider_failure(exc),
                              elapsed_seconds=time.monotonic()-started,
                              transport_exception=type(exc.__cause__).__name__)
                write_json_atomic(path, record)
                print(json.dumps(record), flush=True)
                return
            choice = answer.choices[0] if answer.choices else None
            text = (choice.message.content or "") if choice else ""
            ok = bool(text.strip() and re.fullmatch(re.escape(model) + r"(?:-\d{4}-\d{2}-\d{2})?", answer.model or ""))
            record.update(status="complete" if ok else "incomplete", raw=text, reported_model=answer.model,
                          elapsed_seconds=time.monotonic()-started,
                          finish_reason=choice.finish_reason if choice else None,
                          usage=answer.usage.model_dump() if answer.usage else None)
            write_json_atomic(path, record)
            print(key, record["status"], record["finish_reason"],
                  (record["usage"] or {}).get("total_tokens"), flush=True)
            if not ok:
                return


def constraint_diagnostic(metrics):
    """Count attribute and full-value matches separately without changing Slot F1."""
    gold = set(metrics["gold_frame"]["constraint_value"])
    pred = set(metrics["predicted_frame"]["constraint_value"])
    expected = {json.loads(v)["attribute"] for v in gold}
    emitted = {json.loads(v)["attribute"] for v in pred}
    return {
        "expected_keys": sorted(expected), "emitted_keys": sorted(emitted),
        "matched_keys": sorted(expected & emitted),
        "value_tp": len(pred & gold), "value_fp": len(pred - gold), "value_fn": len(gold - pred),
        "all_slots_tp": metrics["slot_true_positives"], "all_slots_fp": metrics["slot_false_positives"],
        "all_slots_fn": metrics["slot_false_negatives"],
    }


def summarize(tasks, folder, refs, ontology, *, root=None):
    result = {m: [] for m in METHODS}
    uses, attempts, text_retrieval = [], {}, {m: {} for m in METHODS[1:]}
    for key, method, item, evidence, _, _ in tasks:
        if method != "direct_llm":
            sources = {s["source_context_id"] for s in evidence["source_chunks"]}
            reference = set(refs[item["id"]]["gold_context_ids"])
            text_retrieval[method][item["id"]] = {
                "retrieved": sorted(sources), "reference": sorted(reference),
                "hits": len(sources & reference), "missing": sorted(reference - sources),
            }
        path = folder / "calls" / (key + ".json")
        if not path.exists():
            continue
        call = load_json(path)
        if (call["id"], call["method"], call["model"]) != (item["id"], method, folder.name):
            raise ValueError(f"Checkpoint belongs to a different pilot case: {key}")
        attempts[key] = call["status"]
        uses.append(call.get("usage"))
        if call["status"] != "complete":
            continue
        row = {**item, "method": method, "finish_reason": call["finish_reason"],
               "retrieval": {"evidence": evidence, "response": call["raw"]}}
        scored = full.score_row(row, refs[item["id"]], ontology)
        result[method].append(scored)
    completed = sum(map(len, result.values()))
    common = set.intersection(*({row["id"] for row in rows} for rows in result.values()))
    status = {"diagnostic_only": True, "model": folder.name, "completed": completed, "expected": LIMIT,
              "attempts": attempts, "common_ids": sorted(common),
              "missing_usage": sum(not u for u in uses),
              "truncated": sum(r["finish_reason"] == "length" for rows in result.values() for r in rows),
              "usage": {key: sum(u[key] for u in uses if u) for key in
                        ("prompt_tokens", "completion_tokens", "total_tokens")} if any(uses) else None}
    coverage = (root or OUT) / "local/source_coverage.json"
    if coverage.exists() and load_json(coverage) != text_retrieval:
        raise ValueError("Source coverage changed. Verify the pilot trace before comparing prompts.")
    if not coverage.exists():
        write_json_atomic(coverage, text_retrieval)
    if completed:
        write_json_atomic(folder / "predictions.json", result)
        if folder.parent.name == "constraint_vocabulary":
            diagnostics = {
                m: {r["id"]: constraint_diagnostic(r["metrics"]) for r in rows}
                for m, rows in result.items()
            }
            write_json_atomic(folder / "constraint_diagnostics.json", diagnostics)
    if completed == LIMIT:
        status["methods"] = {m: full.summarize(rows)["overall"] for m, rows in result.items()}
    write_json_atomic(folder / "summary.json", status)
    print(json.dumps(status, indent=2))


async def main(args):
    profile, contexts, ontology, schema, inputs, refs, hashes = full.snapshot()
    selected = sample(inputs, refs)
    root = OUT
    if args.policy_aware:
        profile = dict(profile, policy_aware_retrieval=True)
        root = OUT / "policy_aware"
        versions = {name: sha256_file(ROOT / name) for name in (
            "hyperrag/policy_retrieval.py", "hyperrag/operate.py", "hyperrag/ontology.py",
            "reproduce/deploy_onto_hyperrag.py", "reproduce/run_v35_e2e.py",
            "reproduce/configs/onto_hyperrag_v35_source_repaired.json",
            "outputs/v35_budget_pilot/inputs/plain_a.json", "outputs/v35_budget_pilot/inputs/plain_b.json",
        )}
        marker = root / "local/retrieval_protocol.json"
        if marker.exists() and load_json(marker) != versions:
            raise ValueError("Retrieval changed. Archive the policy-aware pilot before creating a new trace.")
        if not marker.exists():
            if (marker.parent / "retrieval.json").exists():
                raise ValueError("Unversioned policy-aware trace.")
            marker.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(marker, versions)
    trace = await prepare(profile, contexts, ontology, schema, selected, root=root)
    instructions = full.output_instructions(contexts, ontology, schema, args.constraint_vocabulary, args.strict_fields)
    tasks = make_tasks(selected, trace, instructions)
    requested = select_tasks(tasks, args.intent_id, args.method)
    model = args.model or profile["chat_model"]
    output = root / "strict_fields" if args.strict_fields else root
    folder = (output / "constraint_vocabulary" if args.constraint_vocabulary else output) / model
    config = {
        "scope": "V3.5 budget pilot only. Hash retrieval. Source-only AI phrase groups for both graph baselines.",
        "model": model, "seed": SEED, "sample": selected, "gold_sha256": hashes["gold_slot_triples.json"],
        "methods": METHODS, "chat_call_cap": LIMIT, "completion_cap_per_call": MAX_OUTPUT,
        "reasoning_effort": reasoning(model), "retrieval": "512-d hash; local keywords; up to 6 texts and 10 edges",
        "prompt_tokens_estimate": sum(t[-1] for t in tasks), "max_retries": 0,
        "source_sha256": profile["dataset_sha256"], "trace_sha256": sha256_file(root / "local/retrieval.json"),
        "messages_sha256": hashlib.sha256(json.dumps([t[4] for t in tasks]).encode()).hexdigest(),
    }
    if args.policy_aware:
        config["policy_aware_retrieval"] = versions
    if args.strict_fields:
        config.update(strict_fields=True, system_prompt=instructions)
    if args.constraint_vocabulary:
        config["system_prompt"] = instructions
        config["schema_code_sha256"] = sha256_file(ROOT / "reproduce/v35_constraint_vocabulary.py")
    manifest = folder / "protocol.json"
    if manifest.exists() and load_json(manifest) != json.loads(json.dumps(config)):
        raise ValueError("Changed pilot protocol. Do not mix responses.")
    if not manifest.exists():
        write_json_atomic(manifest, config)
    print("Selected cases:", len(requested), "Prompt tokens (estimated):", sum(t[-1] for t in requested))
    for key, _, _, pack, _, size in requested:
        content = compact(pack)
        print(key, "texts", len(content.get("texts", [])), "edges", len(content.get("links", [])), "tokens", size)
    if args.execute:
        await execute(requested, config["model"], folder, args.stop_after)
    summarize(tasks, folder, refs, ontology, root=root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, help="Explicit pilot-only override, no automatic fallback.")
    parser.add_argument("--policy-aware", action="store_true", help="Use a separate policy-aware retrieval trace.")
    parser.add_argument("--strict-fields", action="store_true", help="Use shared field and conditional rules.")
    parser.add_argument("--constraint-vocabulary", action="store_true",
                        help="Test the source-derived attribute vocabulary in isolated checkpoints.")
    parser.add_argument("--intent-id", help="Restrict generation to one of the original five pilot IDs.")
    parser.add_argument("--method", choices=METHODS,
                        help="Restrict generation to one method. Combine with --intent-id for one case.")
    parser.add_argument("--execute", action="store_true", help="Use the configured paid chat endpoint.")
    parser.add_argument("--stop-after", type=int, choices=range(1, LIMIT+1), default=LIMIT)
    asyncio.run(main(parser.parse_args()))
