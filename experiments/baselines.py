"""Baseline retrieval adapted from iMoonLab/Hyper-RAG (Apache-2.0) by huimin jing."""

import asyncio
import json

from hyperrag import HyperRAG, QueryParam
from hyperrag.evidence import prepare_translation_evidence
from hyperrag.operate import (
    _apply_retrieval_budget_and_rerank, _serialize_entity_set, _serialize_text_unit,
)
from hyperrag.prompt import GRAPH_FIELD_SEP, PROMPTS
from hyperrag.utils import EmbeddingFunc, split_string_by_multi_markers, truncate_list_by_token_size

METHODS = ("direct_llm", "naive_rag", "graphrag", "hyperrag", "onto_hyperrag")


def build_plain(path, cfg, contract, chat, embed):
    """The three retrieval baselines share an index built from raw source text."""
    return HyperRAG(
        working_dir=str(path), llm_model_func=chat, llm_model_name=contract["chat_model"],
        llm_model_max_async=2, embedding_func_max_async=2, entity_extract_max_gleaning=0,
        embedding_func=EmbeddingFunc(contract["embedding_dimension"], 8192, embed),
        chunk_token_size=cfg["chunk_tokens"], chunk_overlap_token_size=cfg["chunk_overlap_tokens"],
        tiktoken_model_name=cfg["tokenizer"], enable_llm_cache=False,
        ontology_enabled=False, ontology_fact_source_mode="llm",
        retrieval_evidence_budget=cfg["selected_chunks"],
        addon_params={"plain_index": True, "skip_llm_summarization": True,
                      "cosine_better_than_threshold": cfg["cosine_threshold"]},
    )


async def retrieve(method, rag, query, profile):
    if method == "direct_llm":
        return {}
    if method == "onto_hyperrag":
        return await prepare_translation_evidence(rag, query, profile)
    cfg = profile["deployment_defaults"]
    param = QueryParam(top_k=cfg["top_k_per_channel"],
                       max_token_for_text_unit=cfg["text_candidate_tokens_per_channel"])
    config = rag._build_global_config()
    if method == "naive_rag":
        result = await naive(query, rag.chunks_vdb, rag.text_chunks, param, config)
    elif method == "graphrag":
        result = await pairwise(query, rag.chunk_entity_relation_hypergraph, rag.relationships_vdb,
                                rag.text_chunks, param, config)
    elif method == "hyperrag":
        raw = await rag.llm_model_func(PROMPTS["keywords_extraction"].format(query=query))
        try:
            keywords = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            config["baseline_keywords"] = tuple(
                ", ".join(keywords.get(k, [])) for k in ("low_level_keywords", "high_level_keywords")
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("HyperRAG keyword extraction returned invalid JSON.") from exc
        from hyperrag.operate import hyper_query
        result = await hyper_query(query, rag.chunk_entity_relation_hypergraph,
                                   rag.entities_vdb, rag.relationships_vdb, rag.text_chunks,
                                   param, config)
    else:
        raise ValueError(f"Unknown method {method}")
    return {"retrieved_nodes": result.get("entities", []),
            "hyperedges": result.get("hyperedges", [])[:cfg["selected_hyperedges"]],
            "source_chunks": result.get("text_units", [])[:cfg["selected_chunks"]]}


async def pairwise(query, knowledge_hypergraph_inst, relationships_vdb, text_chunks_db,
                   query_param, global_config):
    relation_keywords = query

    def filter_pairwise_edges(edges):
        return [e for e in edges if isinstance(e.get("id_set"), (list, tuple)) and len(e["id_set"]) == 2]

    if relation_keywords:
        results = await relationships_vdb.query(
            relation_keywords,
            top_k=max(query_param.top_k, query_param.top_k * 4),
        )
        results = sorted(
            results,
            key=lambda item: (
                float(item.get("distance", float("inf"))),
                tuple(item.get("id_set", [])),
            ),
        )
        if not len(results):
            return {}
        edge_datas = await asyncio.gather(
            *[knowledge_hypergraph_inst.get_hyperedge(r['id_set']) for r in results]
        )
        edge_degree = await asyncio.gather(
            *[knowledge_hypergraph_inst.hyperedge_degree(e['id_set']) for e in results]
        )
        edge_datas = [
            {
                "id_set": k["id_set"],
                "rank": d,
                "retrieval_distance": (
                    float(k["distance"])
                    if k.get("distance") is not None
                    else None
                ),
                **v,
            }
            for k, v, d in zip(results, edge_datas, edge_degree)
            if v is not None
        ]
        edge_datas = filter_pairwise_edges(edge_datas)[: query_param.top_k]
        edge_datas = sorted(
            edge_datas,
            key=lambda x: (
                x.get("retrieval_distance")
                if x.get("retrieval_distance") is not None
                else float("inf"),
                -(x.get("weight", 0) or 0),
                -(x.get("rank", 0) or 0),
                tuple(x.get("id_set", [])),
            ),
        )
        edge_datas = truncate_list_by_token_size(
            edge_datas,
            key=lambda x: x["description"],
            max_token_size=query_param.max_token_for_relation_context,
        )
        entity_names = set()
        for e in edge_datas:
            for f in e["id_set"]:
                if await knowledge_hypergraph_inst.has_vertex(f):
                    entity_names.add(f)
        entity_names = sorted(entity_names)
        node_datas = await asyncio.gather(
            *[knowledge_hypergraph_inst.get_vertex(entity_name) for entity_name in entity_names]
        )
        node_degrees = await asyncio.gather(
            *[knowledge_hypergraph_inst.vertex_degree(entity_name) for entity_name in entity_names]
        )
        node_datas = [
            {**n, "entity_name": k, "rank": d}
            for k, n, d in zip(entity_names, node_datas, node_degrees)
            if n is not None
        ]
        node_datas = truncate_list_by_token_size(
            node_datas,
            key=lambda x: x["description"],
            max_token_size=query_param.max_token_for_entity_context,
        )
        text_units = [
            split_string_by_multi_markers(dp["source_id"], [GRAPH_FIELD_SEP])
            for dp in edge_datas
        ]
        all_text_units_lookup = {}
        for index, unit_list in enumerate(text_units):
            for c_id in unit_list:
                if c_id not in all_text_units_lookup:
                    all_text_units_lookup[c_id] = {
                        "data": await text_chunks_db.get_by_id(c_id),
                        "order": index,
                    }
        all_text_units = [
            {"id": k, **v} for k, v in all_text_units_lookup.items() if v is not None and v["data"] is not None
        ]
        all_text_units = sorted(all_text_units, key=lambda x: x["order"])
        all_text_units = truncate_list_by_token_size(
            all_text_units,
            key=lambda x: x["data"]["content"],
            max_token_size=query_param.max_token_for_text_unit,
        )
        all_text_units = [
            {
                "chunk_id": t["id"],
                **t["data"],
            }
            for t in all_text_units
        ]
        payload = {
            "entities": [
                {
                    "id": i,
                    "entity_name": n["entity_name"],
                    "entity_type": n.get("entity_type", "UNKNOWN"),
                    "description": n.get("description", "UNKNOWN"),
                    "additional_properties": n.get("additional_properties", "UNKNOWN"),
                    "rank": n["rank"]
                }
                for i, n in enumerate(node_datas)
            ],
            "hyperedges": [
                {
                    "id": i,
                    "entity_set": _serialize_entity_set(e["id_set"]),
                    "description": e["description"],
                    "keywords": e["keywords"],
                    "weight": e["weight"],
                    "rank": e["rank"],
                    "retrieval_distance": e.get("retrieval_distance"),
                    "arity": e.get("arity", len(e["id_set"])),
                    "relation_level": e.get("relation_level", "high_order" if len(e["id_set"]) >= 3 else "pairwise"),
                    "relation_origins": e.get("relation_origins", []),
                    "is_auxiliary": e.get("is_auxiliary", False),
                    "relation_assertions": e.get("relation_assertions", []),
                    "temporal_observations": e.get("temporal_observations", []),
                }
                for i, e in enumerate(edge_datas)
            ],
            "text_units": [
                _serialize_text_unit(t, i) for i, t in enumerate(all_text_units)
            ]
        }
        return _apply_retrieval_budget_and_rerank(query, payload, global_config)
    return {}


async def naive(query, chunks_vdb, text_chunks_db, query_param, global_config):
    results = await chunks_vdb.query(
        query, top_k=max(query_param.top_k, query_param.top_k * 4)
    )
    results = sorted(
        results,
        key=lambda item: (
            float(item.get("distance", float("inf"))),
            str(item.get("id", "")),
        ),
    )[: query_param.top_k]
    if not len(results):
        return {}
    chunks_ids = [r["id"] for r in results]
    chunks = await text_chunks_db.get_by_ids(chunks_ids)
    retrieved_chunks = [
        {
            "chunk_id": chunk_id,
            **chunk,
        }
        for chunk_id, chunk in zip(chunks_ids, chunks)
        if chunk is not None
    ]

    selected_chunks = truncate_list_by_token_size(
        retrieved_chunks,
        key=lambda x: x["content"],
        max_token_size=query_param.max_token_for_text_unit,
    )

    units = [_serialize_text_unit(chunk, i) for i, chunk in enumerate(selected_chunks)]
    return _apply_retrieval_budget_and_rerank(
        query, {"entities": [], "hyperedges": [], "text_units": units}, global_config
    )
