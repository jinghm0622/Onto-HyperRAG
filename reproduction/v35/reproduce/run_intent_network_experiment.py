import argparse
import asyncio
import hashlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from hyperrag import HyperRAG, QueryParam
from hyperrag.utils import EmbeddingFunc
try:
    from hyperrag.llm import openai_embedding, openai_complete_if_cache
except ImportError:
    openai_embedding = None
    openai_complete_if_cache = None

try:
    from my_config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
    from my_config import EMB_API_KEY, EMB_BASE_URL, EMB_MODEL, EMB_DIM
except ImportError:
    LLM_API_KEY = None
    LLM_BASE_URL = None
    LLM_MODEL = None
    EMB_API_KEY = None
    EMB_BASE_URL = None
    EMB_MODEL = None
    EMB_DIM = None


ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "datasets" / "intent_network"

INTENT_JSON_RESPONSE_TYPE = """
Return exactly one valid JSON object. Do not wrap it in markdown fences. Do not add text before or after the JSON.

Use this schema:
{
  "intent_frame": {
    "service": "canonical_service_id",
    "services": ["all_canonical_service_ids_in_the_intent"],
    "source": "source endpoint or null",
    "destination": "destination endpoint or null",
    "constraint_concepts": ["canonical_constraint_id"],
    "constraints": {
      "latency": {"op": "<", "value": 50, "unit": "ms"},
      "bandwidth": {"op": ">=", "value": 20, "unit": "Mbps"},
      "degraded_links": {"op": "=", "value": "avoid", "unit": null}
    },
    "actions": ["canonical_action_id"],
    "resources": ["canonical_resource_id"],
    "conditions": ["condition_name"]
  },
  "policy_template": {
    "traffic_selector": {
      "src_host": "source host or null",
      "dst_host": "destination host or null",
      "service": "canonical_service_id",
      "ip_proto": "udp|tcp|null",
      "dst_port": 5000
    },
    "qos_policy": {},
    "routing_policy": {},
    "resilience_policy": {},
    "security_policy": {}
  },
  "translated_requirements": [
    "one concise concrete network requirement"
  ],
  "evidence_grounded_explanation": "one concise explanation grounded in retrieved hyperedges and chunks"
}

Rules:
- Use canonical ontology concept IDs exactly for service, services, constraint_concepts, actions, and resources.
- When `conditions` denotes a network state present in the ontology, use its canonical state ID; keep non-ontology runtime triggers as concise normalized strings.
- Include only concepts directly needed by the user intent.
- Prefer evidence from the Ontology Evidence Pack and Policy Template when present.
- Do not invent unsupported constraints, actions, resources, thresholds, paths, or ports.
- Keep translated_requirements to 3-6 short items.
- Normalize all required network states into intent_frame.constraints, including service quality targets, security/isolation requirements, path requirements, and traffic-handling requirements.
- Represent each constraint as an attribute plus operator, value, and unit when applicable. Preserve the comparison operator exactly; do not convert units or treat < as equivalent to <=.
- Keep ontology concept IDs in constraint_concepts and measurable/policy conditions in constraints. Use conditions only for runtime triggers or environmental situations.
- Preserve evidence-style constraint keys when available, e.g., nearest_egress=true, encrypted_overlay=true, finance_guest_separation=true, internet_unknown_flows=inspect_first, degraded_links=avoid, and latency<50ms.
- Use intent_frame.conditions only for runtime triggers or environmental situations. Do not place evaluable requirements only in conditions; if a condition is also a required network state, duplicate or normalize it under constraints.
- For cross-service intents, keep service-specific constraints explicit, for example constraints.video.nearest_egress=true and constraints.finance.finance_guest_separation=true.
""".strip()

COMPACT_INTENT_JSON_RESPONSE_TYPE = """
Return one valid compact JSON object only, with keys: intent_frame, policy_template, translated_requirements, evidence_grounded_explanation.

intent_frame must include service or services, constraint_concepts, constraints, actions, resources, and optional conditions.
Use canonical ontology IDs from the retrieved evidence for services, constraint_concepts, actions, and resources.
When `conditions` contains a network state defined by the ontology, use its canonical state ID.
Normalize all required network states into intent_frame.constraints, including latency/bandwidth targets, isolation, encryption, path, egress, failure, and traffic-handling requirements.
Represent measurable conditions with attribute, operator, value, and unit when available; preserve operator and unit distinctions without unit conversion.
Keep ontology-level requirement concepts in constraint_concepts, and use conditions only for runtime triggers.
Preserve evidence-style constraint facts when available, e.g., latency<50ms, degraded_links=avoid, nearest_egress=true, encrypted_overlay=true, finance_guest_separation=true, internet_unknown_flows=inspect_first.
Use conditions only for runtime triggers; do not put evaluable requirements only in conditions.
Do not invent unsupported services, constraints, actions, resources, thresholds, paths, or ports.
Keep translated_requirements to 3-6 concise items.
""".strip()

INTENT_FRAME_JSON_COMPACT_RESPONSE_TYPE = """
Return one valid compact JSON object only:
{"intent_frame":{"service":null,"services":[],"constraint_concepts":[],"constraints":{},"actions":[],"resources":[],"conditions":[]}}

Use canonical ontology IDs from the retrieved evidence for services, constraint_concepts, actions, and resources.
When `conditions` contains a network state defined by the ontology, use its canonical state ID.
Normalize all required network states into constraints, including latency/bandwidth targets, isolation, encryption, path, egress, failure, and traffic-handling requirements.
Represent each measurable condition with an attribute, operator, value, and unit when available. Preserve < versus <= and do not convert units.
Use constraint_concepts for canonical ontology IDs and conditions only for runtime triggers.
Preserve evidence-style constraint facts when available, e.g., latency<50ms, degraded_links=avoid, nearest_egress=true, encrypted_overlay=true, finance_guest_separation=true, internet_unknown_flows=inspect_first.
Use conditions only for runtime triggers; do not put evaluable requirements only in conditions.
Do not invent unsupported services, constraints, actions, resources, thresholds, paths, or ports.
""".strip()

MINIMAL_SLOT_SYSTEM_PROMPT = """
Return only valid compact JSON:
{"intent_frame":{"service":null,"services":[],"constraint_concepts":[],"constraints":{},"actions":[],"resources":[],"conditions":[]}}
Represent measurable constraints with an attribute, operator, value, and unit when available; preserve < versus <= and do not convert units. Use conditions only for runtime triggers.
Use only given evidence/draft IDs. No markdown. No explanation.
Use canonical ontology state IDs in `conditions` when available; use non-ontology trigger strings only when needed.
""".strip()


def _first_non_empty(*values):
    for value in values:
        if value not in (None, ""):
            return value
    return None


def _resolve_runtime_config(args):
    llm_api_key = _first_non_empty(
        args.llm_api_key,
        os.getenv("HYPERRAG_LLM_API_KEY"),
        LLM_API_KEY,
        os.getenv("LLM_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
    )
    llm_base_url = _first_non_empty(
        args.llm_base_url,
        os.getenv("HYPERRAG_LLM_BASE_URL"),
        LLM_BASE_URL,
        os.getenv("LLM_BASE_URL"),
        os.getenv("OPENAI_BASE_URL"),
    )
    llm_model = _first_non_empty(
        args.llm_model,
        os.getenv("HYPERRAG_LLM_MODEL"),
        LLM_MODEL,
        os.getenv("LLM_MODEL"),
    )

    emb_api_key = _first_non_empty(
        args.emb_api_key,
        os.getenv("HYPERRAG_EMB_API_KEY"),
        EMB_API_KEY,
        os.getenv("EMB_API_KEY"),
        llm_api_key,
    )
    emb_base_url = _first_non_empty(
        args.emb_base_url,
        os.getenv("HYPERRAG_EMB_BASE_URL"),
        EMB_BASE_URL,
        os.getenv("EMB_BASE_URL"),
        llm_base_url,
    )
    emb_model = _first_non_empty(
        args.emb_model,
        os.getenv("HYPERRAG_EMB_MODEL"),
        EMB_MODEL,
        os.getenv("EMB_MODEL"),
    )
    emb_dim = _first_non_empty(
        args.emb_dim,
        os.getenv("HYPERRAG_EMB_DIM"),
        EMB_DIM,
        os.getenv("EMB_DIM"),
    )
    emb_dim = int(emb_dim) if emb_dim not in (None, "") else None

    return {
        "llm_api_key": llm_api_key,
        "llm_base_url": llm_base_url,
        "llm_model": llm_model,
        "emb_api_key": emb_api_key,
        "emb_base_url": emb_base_url,
        "emb_model": emb_model,
        "emb_dim": emb_dim,
    }


def _endpoint_domain(url):
    if not url:
        return "default"
    return str(url).replace("https://", "").replace("http://", "").split("/")[0]


def print_runtime_config_summary(runtime_config):
    print(
        json.dumps(
            {
                "runtime_llm_endpoint": _endpoint_domain(runtime_config["llm_base_url"]),
                "runtime_llm_model": runtime_config["llm_model"],
                "runtime_llm_key_set": bool(runtime_config["llm_api_key"]),
                "runtime_embedding_endpoint": _endpoint_domain(runtime_config["emb_base_url"]),
                "runtime_embedding_model": runtime_config["emb_model"],
                "runtime_embedding_dim": runtime_config["emb_dim"],
                "runtime_embedding_key_set": bool(runtime_config["emb_api_key"]),
            },
            ensure_ascii=False,
        )
    )


def build_llm_model_func(runtime_config):
    async def _llm_model_func(
        prompt, system_prompt=None, history_messages=[], **kwargs
    ) -> str:
        if not runtime_config["llm_model"]:
            raise RuntimeError(
                "LLM API is not configured. Provide my_config.py, environment variables, or CLI arguments."
            )
        if openai_complete_if_cache is None:
            raise RuntimeError(
                "OpenAI-compatible LLM dependencies are unavailable. Install optional online dependencies."
            )
        return await openai_complete_if_cache(
            runtime_config["llm_model"],
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=runtime_config["llm_api_key"],
            base_url=runtime_config["llm_base_url"],
            **kwargs,
        )

    return _llm_model_func


def _compact_list(values, limit=8):
    if not isinstance(values, list):
        return []
    return values[:limit]


def build_minimal_slot_generation_prompt(
    question: str, retrieval: dict, level: str = "full"
) -> str:
    evidence_pack = retrieval.get("ontology_evidence_pack", {}) if isinstance(retrieval, dict) else {}
    draft_frame = (
        evidence_pack.get("predicted_intent_frame")
        or (retrieval.get("intent_translation", {}) if isinstance(retrieval, dict) else {}).get("intent_frame")
        or {}
    )
    compact_frame = {
        key: draft_frame.get(key)
        for key in [
            "service",
            "services",
            "constraint_concepts",
            "constraint_facts",
            "constraints",
            "actions",
            "resources",
            "conditions",
        ]
        if draft_frame.get(key) not in (None, [], {}, "")
    }
    if level == "ultra":
        edge_limit = 1
        chunk_limit = 0
        list_limit = 4
        fact_limit = 6
    elif level == "tiny":
        edge_limit = 3
        chunk_limit = 2
        list_limit = 5
        fact_limit = 8
    else:
        edge_limit = 5
        chunk_limit = 4
        list_limit = 8
        fact_limit = 12

    compact_edges = []
    for edge in evidence_pack.get("supporting_hyperedges", [])[:edge_limit]:
        compact_edges.append(
            {
                "concepts": _compact_list(edge.get("entity_set", []), list_limit),
                "overlap": _compact_list(edge.get("overlap_concepts", []), list_limit),
                "arity": edge.get("arity"),
                "relation_assertions": edge.get("relation_assertions", []),
            }
        )
    compact_chunks = []
    for chunk in evidence_pack.get("supporting_chunks", [])[:chunk_limit]:
        compact_chunks.append(
            {
                "concepts": _compact_list(chunk.get("concepts", []), list_limit),
                "constraints": _compact_list(chunk.get("constraints", []), list_limit),
                "source": chunk.get("source"),
                "destination": chunk.get("destination"),
            }
        )
    prompt_payload = {
        "question": question,
        "constraint_facts": _compact_list(evidence_pack.get("constraint_facts", []), fact_limit),
        "draft_intent_frame": compact_frame,
    }
    if level != "ultra":
        prompt_payload["query_concepts"] = _compact_list(evidence_pack.get("query_concepts", []), list_limit)
        prompt_payload["matched_query_concepts"] = _compact_list(evidence_pack.get("matched_query_concepts", []), list_limit)
        prompt_payload["key_hyperedges"] = compact_edges
    if level == "full":
        prompt_payload["key_chunks"] = compact_chunks
    return json.dumps(prompt_payload, ensure_ascii=False, separators=(",", ":"))


def build_embedding_func(runtime_config):
    async def _embedding_func(texts: list[str]) -> np.ndarray:
        if not runtime_config["emb_model"]:
            raise RuntimeError(
                "Embedding API is not configured. Provide my_config.py, environment variables, CLI arguments, or use --embedding-backend hash."
            )
        if openai_embedding is None:
            raise RuntimeError(
                "OpenAI-compatible embedding dependencies are unavailable. Install optional online dependencies "
                "or use --embedding-backend hash."
            )
        return await openai_embedding(
            texts,
            model=runtime_config["emb_model"],
            api_key=runtime_config["emb_api_key"],
            base_url=runtime_config["emb_base_url"],
        )

    return _embedding_func


async def stub_llm_model_func(
    prompt, system_prompt=None, history_messages=[], **kwargs
) -> str:
    raise RuntimeError(
        "This run path should not require an LLM call. If you see this error, switch to "
        "--retrieve-only --keyword-mode ontology_rule --fact-mode annotations or provide my_config.py."
    )


def hash_embedding(texts: list[str], dim: int) -> np.ndarray:
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest[:8], 16) % dim
            sign = -1.0 if int(digest[8:16], 16) % 2 else 1.0
            vectors[row, index] += sign
        norm = np.linalg.norm(vectors[row])
        if norm > 0:
            vectors[row] /= norm
    return vectors


async def hash_embedding_func(texts: list[str], dim: int) -> np.ndarray:
    return hash_embedding(texts, dim)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json_atomic(path: Path, data):
    """Write JSON through a same-directory temporary file to preserve checkpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary_path, path)
                break
            except PermissionError:
                # Antivirus/indexing services on Windows can briefly hold a
                # just-written checkpoint. Retry the atomic replace before
                # failing the experiment run.
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source_disjoint_manifest(path: Path):
    manifest = load_json(Path(path))
    if not isinstance(manifest, dict):
        raise ValueError("Source-disjoint manifest must be a JSON object.")
    fields = (
        "evidence_context_ids",
        "hyperedge_context_ids",
        "test_question_ids",
    )
    values = {field: manifest.get(field) for field in fields}
    for field, items in values.items():
        if (
            not isinstance(items, list)
            or not items
            or any(not isinstance(item, str) or not item.strip() for item in items)
        ):
            raise ValueError(
                f"Source-disjoint manifest field {field!r} must be a non-empty array of non-empty strings."
            )
        if len(items) != len(set(items)):
            raise ValueError(f"Source-disjoint manifest field {field!r} contains duplicate IDs.")
    split = {field: set(items) for field, items in values.items()}
    if not split["hyperedge_context_ids"] <= split["evidence_context_ids"]:
        raise ValueError(
            "Every hyperedge source context must also be included in evidence_context_ids."
        )
    split["strict_source_disjoint"] = bool(manifest.get("strict_source_disjoint", False))
    return split


def normalize_source_text(value):
    return " ".join(str(value or "").split()).casefold()


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def dependency_versions():
    packages = (
        "numpy",
        "nano-vectordb",
        "openai",
        "pydantic",
        "tenacity",
        "tiktoken",
        "hypergraph-db",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def build_run_metadata(
    args,
    output_path: Path,
    contexts: list,
    questions: list,
    data_fingerprint: str,
    runtime_config: dict,
    construction_ontology_enabled: bool,
    retrieval_ontology_enabled: bool,
    rerank_weights: dict,
):
    manifest_path = Path(args.source_disjoint_manifest) if args.source_disjoint_manifest else None
    return {
        "schema_version": "onto-hyperrag.run-metadata.v1",
        "status": "running",
        "created_at_utc": utc_timestamp(),
        "updated_at_utc": utc_timestamp(),
        "experiment_name": args.experiment_name or output_path.stem,
        "dataset": {
            "fingerprint_sha256": data_fingerprint,
            "context_count_indexed": len(contexts),
            "question_count_selected": len(questions),
            "question_ids_selected": [item.get("id") for item in questions],
        },
        "source_disjoint_manifest": (
            {
                "filename": manifest_path.name,
                "sha256": sha256_file(manifest_path),
            }
            if manifest_path
            else None
        ),
        "configuration": {
            "mode": args.mode,
            "build_index": args.build_index,
            "retrieve_only": args.retrieve_only,
            "capture_retrieval_candidates": args.capture_retrieval_candidates,
            "question_split": args.question_split,
            "top_k": args.top_k,
            "evidence_budget": args.evidence_budget,
            "index_source": args.index_source,
            "fact_mode": args.fact_mode,
            "keyword_mode": args.keyword_mode,
            "embedding_backend": args.embedding_backend,
            "embedding_model": runtime_config["emb_model"],
            "embedding_dimension": (
                runtime_config["emb_dim"]
                if args.embedding_backend == "openai"
                else args.hash_embedding_dim
            ),
            "llm_model": runtime_config["llm_model"],
            "ontology_construction_enabled": construction_ontology_enabled,
            "ontology_retrieval_enabled": retrieval_ontology_enabled,
            "ontology_rerank_enabled": args.ontology_rerank,
            **({"state_aware_retrieval": True} if args.state_aware_retrieval else {}),
            **({"state_cue_matching": True} if args.state_cue_matching else {}),
            "hyperedge_rerank_mode": args.hyperedge_rerank_mode,
            "rerank_weights": rerank_weights,
            "retrieval_channel": args.retrieval_channel,
            "compact_context": args.compact_context,
            "slot_evidence_context": args.slot_evidence_context,
            "minimal_slot_llm": args.minimal_slot_llm,
            "minimal_slot_prompt_level": args.minimal_slot_prompt_level,
            "entity_extract_max_gleaning": args.entity_extract_max_gleaning,
            "full_extraction_example": args.full_extraction_example,
            "max_token_for_text_unit": args.max_token_for_text_unit,
            "max_token_for_entity_context": args.max_token_for_entity_context,
            "max_token_for_relation_context": args.max_token_for_relation_context,
            "high_order_ratio": args.high_order_ratio,
            "dual_channel_min_evidence": args.dual_channel_min_evidence,
            "edge_structural_ratio": args.edge_structural_ratio,
            "diverse_fusion_enabled": not args.disable_diverse_fusion,
            "pairwise_projection_enabled": not args.disable_pairwise_projection,
            "ontology_schema_enforced": (
                construction_ontology_enabled
                and not args.disable_ontology_schema_enforcement
            ),
            "omit_ontology_catalog": args.omit_ontology_catalog,
            "response_type": args.response_type,
            "generation_max_tokens": args.generation_max_tokens,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "dependency_versions": dependency_versions(),
        },
        "index_build_seconds": None,
        "completed_question_ids": [],
    }


def prepare_resume_metadata(args, output_path: Path, metadata_path: Path, expected: dict):
    if not args.resume or not output_path.exists():
        return expected
    if not metadata_path.exists():
        raise ValueError(
            f"Cannot safely resume {output_path}: run metadata is missing. "
            "Use a new --working-dir to start a clean run."
        )

    previous = load_json(metadata_path)
    if not isinstance(previous, dict):
        raise ValueError(f"Cannot safely resume: invalid run metadata at {metadata_path}.")
    for field in ("fingerprint_sha256", "question_ids_selected"):
        old_value = previous.get("dataset", {}).get(field)
        new_value = expected.get("dataset", {}).get(field)
        if old_value != new_value:
            raise ValueError(
                f"Cannot resume {output_path}: dataset field {field!r} differs from the saved run."
            )

    old_config = dict(previous.get("configuration", {}))
    new_config = dict(expected.get("configuration", {}))
    # Building an already persisted index is an execution detail; all other
    # configuration fields must match before saved predictions can be reused.
    old_config.pop("build_index", None)
    new_config.pop("build_index", None)
    if old_config != new_config:
        raise ValueError(
            f"Cannot resume {output_path}: the experiment configuration differs from the saved run."
        )
    if previous.get("source_disjoint_manifest") != expected.get("source_disjoint_manifest"):
        raise ValueError(
            f"Cannot resume {output_path}: the source-disjoint manifest differs from the saved run."
        )
    for field in ("python_version", "dependency_versions"):
        if previous.get("environment", {}).get(field) != expected.get("environment", {}).get(field):
            raise ValueError(
                f"Cannot resume {output_path}: environment field {field!r} differs from the saved run."
            )

    expected["created_at_utc"] = previous.get("created_at_utc", expected["created_at_utc"])
    expected["index_build_seconds"] = previous.get("index_build_seconds")
    return expected


def dataset_fingerprint(dataset_dir: Path):
    """Pin the exact data/schema inputs used for a paper result file."""
    files = [
        dataset_dir / "intent_network_contexts.json",
        dataset_dir / "intent_network_contexts_master.json",
        dataset_dir / "questions.json",
        dataset_dir / "intent_network_ontology.json",
        dataset_dir / "intent_network_hyperedge_schema.json",
        dataset_dir / "dataset_summary.json",
    ]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda value: value.name):
        if not path.exists():
            continue
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def estimate_tokens(value):
    """Deterministic estimate for cost reporting when a provider returns no usage."""
    if value is None:
        return 0
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    try:
        import tiktoken

        return len(tiktoken.get_encoding("o200k_base").encode(value))
    except Exception:
        # Conservative fallback used only as an explicitly labelled estimate.
        return len(re.findall(r"\S+", value))


def resolve_response_type(
    value: str,
    ontology: dict | None = None,
    include_ontology_catalog: bool = True,
):
    normalized_value = str(value or "").strip().lower()
    if normalized_value in {
        "intent_frame_json_compact",
        "compact_intent_frame_json",
        "slot_json_compact",
    }:
        return INTENT_FRAME_JSON_COMPACT_RESPONSE_TYPE
    if normalized_value in {
        "intent_json_compact",
        "compact_intent_json",
        "policy_json_compact",
    }:
        return COMPACT_INTENT_JSON_RESPONSE_TYPE
    if normalized_value in {
        "intent_json",
        "policy_json",
        "intent_template_json",
        "structured_intent_json",
    }:
        response_type = INTENT_JSON_RESPONSE_TYPE
        if ontology and include_ontology_catalog:
            grouped = {}
            for concept, info in ontology.items():
                grouped.setdefault(info.get("type", "unknown"), []).append(concept)
            catalog_lines = ["Allowed canonical ontology IDs:"]
            for concept_type in ["service", "constraint", "metric", "state", "action", "resource"]:
                concepts = grouped.get(concept_type, [])
                if concepts:
                    catalog_lines.append(
                        f"- {concept_type}: {', '.join(sorted(concepts))}"
                    )
            response_type = f"{response_type}\n\n" + "\n".join(catalog_lines)
        return response_type
    return value


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR))
    parser.add_argument("--working-dir", default="caches/intent_network")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--mode", choices=["hyper", "hyper-lite", "graph", "naive", "llm"], default="hyper")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-questions", type=int, default=None)
    parser.add_argument(
        "--question-split",
        choices=["all", "explicit", "vague"],
        default="all",
        help="Select the declared evaluation split. Use explicit for the paper's main intent-translation task.",
    )
    parser.add_argument(
        "--question-ids",
        nargs="+",
        default=None,
        help="Optional list of question ids to run, for example inq-001 inq-025.",
    )
    parser.add_argument(
        "--source-disjoint-manifest",
        default=None,
        help="Optional JSON with evidence_context_ids, hyperedge_context_ids, and test_question_ids.",
    )
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--use-ontology", action="store_true")
    parser.add_argument(
        "--ontology-construction",
        choices=["inherit", "on", "off"],
        default="inherit",
        help="Use ontology constraints while constructing the index. inherit follows --use-ontology.",
    )
    parser.add_argument(
        "--ontology-retrieval",
        choices=["inherit", "on", "off"],
        default="inherit",
        help="Use ontology normalization/reranking at query time. inherit follows --use-ontology.",
    )
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument(
        "--capture-retrieval-candidates",
        action="store_true",
        help="Store the pre-reranking candidate pool for controlled offline reranking comparisons.",
    )
    parser.add_argument("--index-source", choices=["master", "plain"], default="master")
    parser.add_argument("--keyword-mode", choices=["llm", "ontology_rule", "query_rule"], default="llm")
    parser.add_argument("--fact-mode", choices=["llm", "annotations", "hybrid", "ontology_match"], default="annotations")
    parser.add_argument("--embedding-backend", choices=["openai", "hash"], default="openai")
    parser.add_argument(
        "--retrieval-channel",
        choices=["dual", "node", "edge"],
        default="dual",
        help="Hypergraph retrieval channel used by hyper mode.",
    )
    parser.add_argument(
        "--evidence-budget",
        type=int,
        default=0,
        help="Maximum number of retrieved text evidence units after channel fusion; 0 disables the cap.",
    )
    parser.add_argument(
        "--ontology-rerank",
        action="store_true",
        help="Rerank the retrieved candidate pool using query-ontology and hyperedge overlap before applying the evidence budget.",
    )
    parser.add_argument(
        "--state-aware-retrieval",
        action="store_true",
        help="Use ontology states to seed retrieval and retain state/action evidence within the existing budget.",
    )
    parser.add_argument(
        "--state-cue-matching", action="store_true",
        help="Combine scoped condition cues with exact state aliases in ontology retrieval.",
    )
    parser.add_argument(
        "--hyperedge-rerank-mode",
        choices=["weighted", "jaccard", "structural"],
        default="weighted",
        help=(
            "Hyperedge ordering used when --ontology-rerank is enabled. "
            "Structural orders by hyperedge degree, then edge weight."
        ),
    )
    parser.add_argument("--rerank-jaccard-weight", type=float, default=0.40)
    parser.add_argument("--rerank-semantic-completeness-weight", type=float, default=0.30)
    parser.add_argument("--rerank-edge-weight", type=float, default=0.20)
    parser.add_argument("--rerank-structural-rank-weight", type=float, default=0.10)
    parser.add_argument(
        "--high-order-ratio",
        type=float,
        default=0.7,
        help="Minimum target fraction of high-order hyperedges in the retained structural evidence.",
    )
    parser.add_argument(
        "--dual-channel-min-evidence",
        type=int,
        default=0,
        help="Minimum text-evidence quota requested from each channel in dual retrieval.",
    )
    parser.add_argument(
        "--edge-structural-ratio",
        type=float,
        default=1.0,
        help="Target fraction of retained dual-channel hyperedges anchored by the relation channel.",
    )
    parser.add_argument(
        "--disable-diverse-fusion",
        action="store_true",
        help="Disable channel-balanced coverage/diversity selection after retrieval.",
    )
    parser.add_argument(
        "--disable-pairwise-projection",
        action="store_true",
        help="Do not create auxiliary pairwise projections from annotated high-order hyperedges.",
    )
    parser.add_argument(
        "--disable-ontology-schema-enforcement",
        action="store_true",
        help="Keep invalid ontology-aligned hyperedges for a construction-quality ablation. Default rejects schema-invalid edges when ontology is enabled.",
    )
    parser.add_argument(
        "--compact-context",
        action="store_true",
        help="Omit repeated long node/edge descriptions from the generation prompt while retaining source chunks.",
    )
    parser.add_argument(
        "--slot-evidence-context",
        action="store_true",
        help="Use a compact ontology/hypergraph slot-evidence summary instead of long CSV evidence tables for final generation.",
    )
    parser.add_argument(
        "--minimal-slot-llm",
        action="store_true",
        help="Retrieve ontology/hypergraph evidence first, then call the LLM with a minimal slot-generation prompt.",
    )
    parser.add_argument(
        "--minimal-slot-prompt-level",
        choices=["full", "tiny", "ultra"],
        default="full",
        help="Prompt size for --minimal-slot-llm. tiny is safer for strict third-party quota pre-consumption.",
    )
    parser.add_argument("--hash-embedding-dim", type=int, default=512)
    parser.add_argument(
        "--entity-extract-max-gleaning",
        type=int,
        default=0,
        help="Extra LLM extraction passes per chunk. Zero minimizes API calls for paper runs.",
    )
    parser.add_argument(
        "--full-extraction-example",
        action="store_true",
        help="Use the original long few-shot extraction example instead of the compact domain example.",
    )
    parser.add_argument("--response-type", default="Multiple Paragraphs")
    parser.add_argument(
        "--generation-max-tokens",
        type=int,
        default=1200,
        help="Maximum completion tokens for final intent generation; does not cap graph extraction calls.",
    )
    parser.add_argument(
        "--omit-ontology-catalog",
        action="store_true",
        help="Do not append the full ontology ID catalog to the intent-json prompt. Evidence packs still contain ontology IDs.",
    )
    parser.add_argument(
        "--max-token-for-text-unit",
        type=int,
        default=1600,
        help="QueryParam token budget for retrieved text chunks.",
    )
    parser.add_argument(
        "--max-token-for-entity-context",
        type=int,
        default=300,
        help="QueryParam token budget for entity context.",
    )
    parser.add_argument(
        "--max-token-for-relation-context",
        type=int,
        default=1600,
        help="QueryParam token budget for relation/hyperedge context.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing result JSON and skip questions that already have saved results.",
    )
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--emb-api-key", default=None)
    parser.add_argument("--emb-base-url", default=None)
    parser.add_argument("--emb-model", default=None)
    parser.add_argument("--emb-dim", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.state_cue_matching and not args.state_aware_retrieval:
        raise SystemExit("--state-cue-matching requires --state-aware-retrieval")
    dataset_dir = Path(args.dataset_dir)
    master_context_path = dataset_dir / "intent_network_contexts_master.json"
    plain_context_path = dataset_dir / "intent_network_contexts.json"
    if args.index_source == "master":
        contexts = load_json(master_context_path)
    elif plain_context_path.exists():
        contexts = load_json(plain_context_path)
    else:
        # Candidate snapshots may keep only the annotated master contexts.
        # Derive the plain-text view deterministically from each source text;
        # the annotation fields remain hidden from plain-text baselines.
        master_contexts = load_json(master_context_path)
        contexts = [item["text"] for item in master_contexts]
    if args.index_source == "plain" and contexts and isinstance(contexts[0], str):
        # Preserve stable context identifiers for fair evidence evaluation while
        # keeping ontology annotations hidden from plain-text baselines.
        master_contexts = load_json(
            dataset_dir / "intent_network_contexts_master.json"
        )
        if len(master_contexts) != len(contexts):
            raise ValueError(
                "Plain and master context files must have the same number of items."
            )
        contexts = [
            {"id": master_contexts[index]["id"], "text": content}
            for index, content in enumerate(contexts)
        ]
    questions = load_json(dataset_dir / "questions.json")
    hyperedge_context_ids = {item.get("id") for item in contexts if item.get("id")}
    if args.question_split != "all":
        questions = [
            item
            for item in questions
            if item.get("input_specificity", "explicit") == args.question_split
        ]
    if args.source_disjoint_manifest:
        split_manifest = load_source_disjoint_manifest(
            Path(args.source_disjoint_manifest)
        )
        evidence_context_ids = split_manifest["evidence_context_ids"]
        hyperedge_context_ids = split_manifest["hyperedge_context_ids"]
        test_question_ids = split_manifest["test_question_ids"]
        available_context_ids = {item.get("id") for item in contexts if item.get("id")}
        available_question_ids = {item.get("id") for item in questions if item.get("id")}
        unknown_context_ids = evidence_context_ids - available_context_ids
        unknown_hyperedge_context_ids = hyperedge_context_ids - available_context_ids
        unknown_question_ids = test_question_ids - available_question_ids
        if unknown_context_ids or unknown_hyperedge_context_ids or unknown_question_ids:
            raise ValueError(
                "Source-disjoint manifest contains unknown IDs: "
                f"evidence_contexts={sorted(unknown_context_ids)}, "
                f"hyperedge_contexts={sorted(unknown_hyperedge_context_ids)}, "
                f"questions={sorted(unknown_question_ids)}"
            )
        test_questions = [item for item in questions if item.get("id") in test_question_ids]
        test_gold_context_ids = {
            context_id
            for item in test_questions
            for context_id in item.get("gold_context_ids", []) or []
        }
        missing_evidence_contexts = sorted(
            test_gold_context_ids - evidence_context_ids
        )
        overlap = sorted(hyperedge_context_ids & test_gold_context_ids)
        context_text_by_id = {
            item.get("id"): item.get("text", "")
            for item in contexts
            if item.get("id")
        }
        test_gold_source_texts = {
            normalize_source_text(context_text_by_id.get(context_id))
            for context_id in test_gold_context_ids
            if context_id in context_text_by_id
        }
        duplicate_source_text_contexts = sorted(
            context_id
            for context_id in hyperedge_context_ids
            if normalize_source_text(context_text_by_id.get(context_id))
            in test_gold_source_texts
        )
        strict_source_disjoint = bool(
            split_manifest.get("strict_source_disjoint", False)
        )
        evidence_source_overlap = sorted(evidence_context_ids & test_gold_context_ids)
        duplicate_evidence_source_texts = sorted(
            context_id
            for context_id in evidence_context_ids
            if normalize_source_text(context_text_by_id.get(context_id))
            in test_gold_source_texts
        )
        if missing_evidence_contexts and not strict_source_disjoint:
            raise ValueError(
                "Every test gold context must remain available in the text evidence index: "
                + ", ".join(missing_evidence_contexts)
            )
        if overlap or duplicate_source_text_contexts:
            raise ValueError(
                "Source-disjoint manifest includes test gold sources in hyperedge construction: "
                + ", ".join(sorted(set(overlap + duplicate_source_text_contexts)))
            )
        if strict_source_disjoint and (
            evidence_source_overlap or duplicate_evidence_source_texts
        ):
            raise ValueError(
                "Strict source-disjoint manifest includes test gold sources in a retrieval index: "
                + ", ".join(
                    sorted(set(evidence_source_overlap + duplicate_evidence_source_texts))
                )
            )
        contexts = [
            item for item in contexts if item.get("id") in evidence_context_ids
        ]
        questions = test_questions
    if args.question_ids:
        selected_ids = set(args.question_ids)
        questions = [item for item in questions if item.get("id") in selected_ids]
    if args.max_questions is not None:
        questions = questions[: args.max_questions]
    if not questions:
        raise ValueError(
            "No evaluation questions were selected. Check the split, manifest, question IDs, and max-questions setting."
        )
    ontology = load_json(dataset_dir / "intent_network_ontology.json")
    schema_path = dataset_dir / "intent_network_hyperedge_schema.json"
    ontology_schema = load_json(schema_path) if schema_path.exists() else {}
    data_fingerprint = dataset_fingerprint(dataset_dir)
    hyperedge_rerank_weights = {
        "jaccard": args.rerank_jaccard_weight,
        "semantic_completeness": args.rerank_semantic_completeness_weight,
        "edge_weight": args.rerank_edge_weight,
        "structural_rank": args.rerank_structural_rank_weight,
    }
    if any(value < 0 for value in hyperedge_rerank_weights.values()) or not any(
        hyperedge_rerank_weights.values()
    ):
        raise ValueError("Reranking weights must be non-negative and have a positive total.")
    construction_ontology_enabled = (
        args.use_ontology
        if args.ontology_construction == "inherit"
        else args.ontology_construction == "on"
    )
    retrieval_ontology_enabled = (
        args.use_ontology
        if args.ontology_retrieval == "inherit"
        else args.ontology_retrieval == "on"
    )

    working_dir = Path(args.working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)
    runtime_config = _resolve_runtime_config(args)
    print_runtime_config_summary(runtime_config)

    llm_required = (
        args.keyword_mode == "llm"
        or not args.retrieve_only
        or (args.build_index and args.fact_mode not in {"annotations"})
    )
    if llm_required and not runtime_config["llm_model"]:
        raise RuntimeError(
            "This experiment setting requires an LLM API. Provide my_config.py, environment variables, CLI arguments, or switch to "
            "--retrieve-only --keyword-mode ontology_rule --fact-mode annotations."
        )
    embedding_required = args.build_index or args.mode in {"hyper", "hyper-lite", "graph", "naive"}

    if args.embedding_backend == "openai":
        if embedding_required:
            if not runtime_config["emb_model"] or not runtime_config["emb_dim"]:
                raise RuntimeError(
                    "Embedding API is not configured. Provide my_config.py, environment variables, CLI arguments, or use --embedding-backend hash."
                )
            embedding_backend = EmbeddingFunc(
                embedding_dim=runtime_config["emb_dim"],
                max_token_size=8192,
                func=build_embedding_func(runtime_config),
            )
        else:
            embedding_backend = EmbeddingFunc(
                embedding_dim=args.hash_embedding_dim,
                max_token_size=8192,
                func=lambda texts: hash_embedding_func(texts, args.hash_embedding_dim),
            )
    else:
        embedding_backend = EmbeddingFunc(
            embedding_dim=args.hash_embedding_dim,
            max_token_size=8192,
            func=lambda texts: hash_embedding_func(texts, args.hash_embedding_dim),
        )

    output_suffix = "ontology" if args.use_ontology else "plain"
    output_name = (
        f"{args.experiment_name}.json"
        if args.experiment_name
        else f"intent_network_{args.mode}_{output_suffix}_{args.keyword_mode}_{'retrieve' if args.retrieve_only else 'full'}.json"
    )
    output_path = working_dir / output_name
    metadata_path = output_path.with_name(f"{output_path.stem}_run_metadata.json")
    run_metadata = build_run_metadata(
        args,
        output_path,
        contexts,
        questions,
        data_fingerprint,
        runtime_config,
        construction_ontology_enabled,
        retrieval_ontology_enabled,
        hyperedge_rerank_weights,
    )
    run_metadata["dataset"]["evidence_context_count"] = len(contexts)
    run_metadata["dataset"]["hyperedge_source_context_count"] = len(
        hyperedge_context_ids
    )
    run_metadata = prepare_resume_metadata(
        args, output_path, metadata_path, run_metadata
    )
    write_json_atomic(metadata_path, run_metadata)

    rag = HyperRAG(
        working_dir=working_dir,
        llm_model_func=build_llm_model_func(runtime_config) if llm_required else stub_llm_model_func,
        embedding_func=embedding_backend,
        entity_extract_max_gleaning=args.entity_extract_max_gleaning,
        compact_entity_extraction_prompt=not args.full_extraction_example,
        # Construction and retrieval are deliberately separated for the
        # reviewer-requested 2x2 ontology ablation.  The runner changes the
        # query-time flag after indexing below.
        ontology_enabled=construction_ontology_enabled,
        ontology=ontology,
        keyword_extraction_mode=args.keyword_mode,
        ontology_fact_source_mode=args.fact_mode,
        retrieval_channel=args.retrieval_channel,
        ontology_rerank_enabled=args.ontology_rerank,
        retrieval_evidence_budget=args.evidence_budget,
        retrieval_high_order_ratio=args.high_order_ratio,
        retrieval_dual_channel_min_evidence=args.dual_channel_min_evidence,
        retrieval_edge_structural_ratio=args.edge_structural_ratio,
        retrieval_diversity_enabled=not args.disable_diverse_fusion,
        retrieval_compact_context=args.compact_context,
        retrieval_slot_evidence_context=args.slot_evidence_context,
        pairwise_projection_enabled=not args.disable_pairwise_projection,
        generation_max_tokens=args.generation_max_tokens,
        skip_graph_index=args.mode == "naive",
        addon_params={
            "skip_llm_summarization": not llm_required,
            "ontology_schema": ontology_schema,
            "enforce_ontology_schema": (
                construction_ontology_enabled and not args.disable_ontology_schema_enforcement
            ),
            "hyperedge_rerank_weights": hyperedge_rerank_weights,
            "hyperedge_rerank_mode": args.hyperedge_rerank_mode,
            "capture_retrieval_candidates": args.capture_retrieval_candidates,
            "retrieval_state_aware": args.state_aware_retrieval,
            "retrieval_state_cues": args.state_cue_matching,
        },
    )

    if args.build_index:
        run_metadata["status"] = "indexing"
        run_metadata["updated_at_utc"] = utc_timestamp()
        write_json_atomic(metadata_path, run_metadata)
        build_started_at = time.perf_counter()
        try:
            if args.source_disjoint_manifest:
                hyperedge_contexts = [
                    item
                    for item in contexts
                    if item.get("id") in hyperedge_context_ids
                ]
                text_only_contexts = [
                    {
                        key: value
                        for key, value in item.items()
                        if key
                        not in {
                            "concepts",
                            "ontology_concepts",
                            "constraints",
                            "hyperedges",
                            "ontology_hyperedges",
                            "relations",
                            "relation_labels",
                        }
                    }
                    for item in contexts
                    if item.get("id") not in hyperedge_context_ids
                ]
                original_skip_graph_index = rag.skip_graph_index
                try:
                    if hyperedge_contexts:
                        rag.skip_graph_index = original_skip_graph_index
                        rag.insert(hyperedge_contexts)
                    if text_only_contexts:
                        rag.skip_graph_index = True
                        rag.insert(text_only_contexts)
                finally:
                    rag.skip_graph_index = original_skip_graph_index
            else:
                rag.insert(contexts)
        except Exception:
            run_metadata["status"] = "index_build_failed"
            run_metadata["updated_at_utc"] = utc_timestamp()
            run_metadata["index_build_seconds"] = round(
                time.perf_counter() - build_started_at, 6
            )
            write_json_atomic(metadata_path, run_metadata)
            raise
        run_metadata["index_build_seconds"] = round(
            time.perf_counter() - build_started_at, 6
        )
        run_metadata["status"] = "running"
        run_metadata["updated_at_utc"] = utc_timestamp()
        write_json_atomic(metadata_path, run_metadata)
    rag.ontology_enabled = retrieval_ontology_enabled

    query_param = QueryParam(
        mode=args.mode,
        top_k=args.top_k,
        return_type="json",
        only_need_context=args.retrieve_only,
        max_token_for_text_unit=args.max_token_for_text_unit,
        max_token_for_entity_context=args.max_token_for_entity_context,
        max_token_for_relation_context=args.max_token_for_relation_context,
        response_type=resolve_response_type(
            args.response_type,
            ontology,
            include_ontology_catalog=not args.omit_ontology_catalog,
        ),
    )

    results = []
    completed_ids = set()
    if args.resume and output_path.exists():
        existing_results = load_json(output_path)
        if not isinstance(existing_results, list):
            raise ValueError(f"Cannot resume: expected a JSON list in {output_path}.")
        existing_ids = [item.get("id") for item in existing_results]
        if any(not item_id for item_id in existing_ids):
            raise ValueError(f"Cannot resume: a saved result has no intent ID in {output_path}.")
        if len(existing_ids) != len(set(existing_ids)):
            raise ValueError(f"Cannot resume: duplicate intent IDs in {output_path}.")
        selected_ids = set(run_metadata["dataset"]["question_ids_selected"])
        unexpected_ids = set(existing_ids) - selected_ids
        if unexpected_ids:
            raise ValueError(
                "Cannot resume: saved results include intents outside the current selection: "
                + ", ".join(sorted(unexpected_ids))
            )
        results = existing_results
        completed_ids = set(existing_ids)
        run_metadata["completed_question_ids"] = sorted(completed_ids)
        print(
            f"Resuming from {output_path}: {len(completed_ids)} saved results will be skipped."
        )

    for item in questions:
        if item.get("id") in completed_ids:
            continue
        query_started_at = time.perf_counter()
        if args.minimal_slot_llm and not args.retrieve_only:
            retrieval_param = QueryParam(
                mode=args.mode,
                top_k=args.top_k,
                return_type="json",
                only_need_context=True,
                max_token_for_text_unit=args.max_token_for_text_unit,
                max_token_for_entity_context=args.max_token_for_entity_context,
                max_token_for_relation_context=args.max_token_for_relation_context,
                response_type=query_param.response_type,
            )
            retrieval = rag.query(item["question"], param=retrieval_param)
            minimal_prompt = build_minimal_slot_generation_prompt(
                item["question"], retrieval, level=args.minimal_slot_prompt_level
            )
            print(
                f"Minimal slot LLM prompt for {item.get('id')}: "
                f"user_chars={len(minimal_prompt)}, system_chars={len(MINIMAL_SLOT_SYSTEM_PROMPT)}, "
                f"level={args.minimal_slot_prompt_level}"
            )
            llm_func = build_llm_model_func(runtime_config)
            retrieval["response"] = asyncio.run(
                llm_func(
                    minimal_prompt,
                    system_prompt=MINIMAL_SLOT_SYSTEM_PROMPT,
                    max_tokens=args.generation_max_tokens,
                )
            )
            completion_metadata = getattr(
                retrieval["response"], "completion_metadata", None
            )
            if completion_metadata:
                retrieval["response_diagnostics"] = completion_metadata
            retrieval["minimal_slot_llm"] = {
                "enabled": True,
                "prompt_chars": len(minimal_prompt),
                "system_prompt_chars": len(MINIMAL_SLOT_SYSTEM_PROMPT),
                "prompt_level": args.minimal_slot_prompt_level,
            }
        else:
            retrieval = rag.query(item["question"], param=query_param)
        if args.retrieve_only and not isinstance(retrieval, dict):
            # Some retrieval paths return a refusal string when no structured
            # context is available. Preserve it as an explicit zero-evidence
            # outcome so downstream diagnostics can distinguish this case.
            retrieval = {
                "entities": [],
                "hyperedges": [],
                "text_units": [],
                "context": "",
                "response": "",
                "retrieval_status": "unstructured_response",
                "raw_retrieval_message": retrieval,
            }
        if isinstance(retrieval, dict):
            completion_metadata = getattr(
                retrieval.get("response"), "completion_metadata", None
            )
            if completion_metadata:
                retrieval["response_diagnostics"] = completion_metadata
        end_to_end_seconds = time.perf_counter() - query_started_at
        retrieval_context = (
            retrieval.get("context", "") if isinstance(retrieval, dict) else ""
        )
        generated_response = (
            retrieval.get("response", "") if isinstance(retrieval, dict) else ""
        )
        results.append(
            {
                **item,
                "retrieval": retrieval,
                "ontology_enabled": retrieval_ontology_enabled,
                "query_mode": args.mode,
                "top_k": args.top_k,
                "timing": {
                    "end_to_end_seconds": round(end_to_end_seconds, 6),
                },
                "cost_estimate": {
                    "method": "local_tokenizer_estimate",
                    "retrieval_context_tokens": estimate_tokens(retrieval_context),
                    "response_tokens": estimate_tokens(generated_response),
                    "note": "Provider billing and hidden reasoning tokens are not available through this interface and are not estimated.",
                },
                "experiment_name": args.experiment_name,
                "experiment_config": {
                    "mode": args.mode,
                    "ontology_enabled": retrieval_ontology_enabled,
                    "ontology_construction_enabled": construction_ontology_enabled,
                    "ontology_retrieval_enabled": retrieval_ontology_enabled,
                    "retrieve_only": args.retrieve_only,
                    "capture_retrieval_candidates": args.capture_retrieval_candidates,
                    "index_source": args.index_source,
                    "keyword_mode": args.keyword_mode,
                    "fact_mode": args.fact_mode,
                    "retrieval_channel": args.retrieval_channel,
                    "ontology_rerank_enabled": args.ontology_rerank,
                    **({"state_aware_retrieval": True} if args.state_aware_retrieval else {}),
                    **({"state_cue_matching": True} if args.state_cue_matching else {}),
                    "hyperedge_rerank_weights": hyperedge_rerank_weights,
                    "hyperedge_rerank_mode": args.hyperedge_rerank_mode,
                    "evidence_budget": args.evidence_budget,
                    "high_order_ratio": args.high_order_ratio,
                    "dual_channel_min_evidence": args.dual_channel_min_evidence,
                    "edge_structural_ratio": args.edge_structural_ratio,
                    "diverse_fusion_enabled": not args.disable_diverse_fusion,
                    "compact_context": args.compact_context,
                    "slot_evidence_context": args.slot_evidence_context,
                    "minimal_slot_llm": args.minimal_slot_llm,
                    "pairwise_projection_enabled": not args.disable_pairwise_projection,
                    "ontology_schema_file": schema_path.name if schema_path.exists() else None,
                    "ontology_schema_version": ontology_schema.get("schema_version"),
                    "ontology_schema_enforced": (
                        construction_ontology_enabled and not args.disable_ontology_schema_enforcement
                    ),
                    "generation_max_tokens": args.generation_max_tokens,
                    "omit_ontology_catalog": args.omit_ontology_catalog,
                    "max_token_for_text_unit": args.max_token_for_text_unit,
                    "max_token_for_entity_context": args.max_token_for_entity_context,
                    "max_token_for_relation_context": args.max_token_for_relation_context,
                    "embedding_backend": args.embedding_backend,
                    "entity_extract_max_gleaning": args.entity_extract_max_gleaning,
                    "compact_entity_extraction_prompt": not args.full_extraction_example,
                    "response_type": args.response_type,
                    "resolved_response_type": resolve_response_type(
                        args.response_type,
                        ontology,
                        include_ontology_catalog=not args.omit_ontology_catalog,
                    ),
                    "llm_model": runtime_config["llm_model"],
                    "embedding_model": runtime_config["emb_model"],
                    "question_split": args.question_split,
                    "source_disjoint_manifest": (
                        Path(args.source_disjoint_manifest).name
                        if args.source_disjoint_manifest
                        else None
                    ),
                    "source_disjoint_manifest_sha256": (
                        sha256_file(Path(args.source_disjoint_manifest))
                        if args.source_disjoint_manifest
                        else None
                    ),
                "strict_source_disjoint": bool(
                    args.source_disjoint_manifest
                    and load_source_disjoint_manifest(
                        Path(args.source_disjoint_manifest)
                    ).get("strict_source_disjoint", False)
                ),
                    "questions_selected": len(questions),
                    "dataset_fingerprint_sha256": data_fingerprint,
                },
            }
        )
        write_json_atomic(output_path, results)
        completed_ids.add(item.get("id"))
        run_metadata["completed_question_ids"] = sorted(completed_ids)
        run_metadata["status"] = "running"
        run_metadata["updated_at_utc"] = utc_timestamp()
        write_json_atomic(metadata_path, run_metadata)
        print(f"Checkpoint saved {len(results)} results to {output_path}")

    if not output_path.exists():
        write_json_atomic(output_path, results)

    run_metadata["completed_question_ids"] = sorted(
        item.get("id") for item in results if item.get("id")
    )
    run_metadata["status"] = "completed"
    run_metadata["updated_at_utc"] = utc_timestamp()
    write_json_atomic(metadata_path, run_metadata)

    print(f"Saved {len(results)} results to {output_path}")


if __name__ == "__main__":
    main()
