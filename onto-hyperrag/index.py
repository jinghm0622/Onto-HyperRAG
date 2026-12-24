"""Build the two indexes and the source-linked hypergraph."""

from .hyperrag import HyperRAG
from .evidence import add_query_aliases
from .prompt import GRAPH_FIELD_SEP
from .utils import EmbeddingFunc, compute_mdhash_id

SOURCE_FIELDS = (
    "id", "text", "source_type", "source_group_id", "source_document",
    "source_section", "source_url",
)


def build_rag(path, ontology, schema, profile, contract, chat, embed):
    settings = profile["deployment_defaults"]
    return HyperRAG(
        working_dir=str(path),
        chunking_strategy=contract.get("chunking_strategy", "token"),
        chunk_token_size=settings["chunk_tokens"],
        chunk_overlap_token_size=settings["chunk_overlap_tokens"],
        tiktoken_model_name=settings["tokenizer"],
        ontology_enabled=True,
        ontology=add_query_aliases(ontology),
        ontology_fact_source_mode=contract["construction"],
        keyword_extraction_mode="ontology_rule",
        pairwise_projection_enabled=False,
        entity_extract_max_gleaning=0,
        retrieval_channel="dual",
        ontology_rerank_enabled=True,
        ontology_rerank_min_score=settings["chunk_filter_score"],
        retrieval_evidence_budget=settings["selected_chunks"],
        retrieval_dual_channel_min_evidence=1,
        retrieval_diversity_enabled=True,
        enable_llm_cache=False,
        llm_model_name=contract["chat_model"],
        llm_model_func=chat,
        llm_model_max_async=2,
        embedding_func=EmbeddingFunc(contract["embedding_dimension"], 8192, embed),
        embedding_func_max_async=2,
        addon_params={
            "paper_retrieval": True,
            "policy_aware_retrieval": profile.get("policy_aware_retrieval", False),
            "enforce_ontology_schema": True,
            "ontology_schema": schema,
            "cosine_better_than_threshold": settings["cosine_threshold"],
            "hyperedge_rerank_mode": "weighted",
            "hyperedge_rerank_weights": profile["rerank_weights"],
            "retrieval_text_query_concept_filter": True,
            "skip_llm_summarization": True,
        },
    )


async def index_documents(rag, contexts, ontology, construction):
    documents = contexts if construction == "annotations" else [
        {key: row[key] for key in SOURCE_FIELDS if key in row} for row in contexts
    ]
    await rag.ainsert(documents)
    graph = rag.chunk_entity_relation_hypergraph
    nodes = sorted(await graph.get_all_vertices())
    members = sorted(tuple(sorted(edge)) for edge in await graph.get_all_hyperedges())
    if len(await rag.full_docs.all_keys()) != len(contexts) or not members:
        raise RuntimeError("The index build did not persist every source context and a nonempty hypergraph.")
    if not set(nodes) <= ontology.keys() or any(len(edge) < 3 for edge in members):
        raise RuntimeError("The graph contains a noncanonical node or a non-primary edge.")
    available_chunks = set(await rag.text_chunks.all_keys())
    edges = []
    for edge in members:
        data = await graph.get_hyperedge(edge)
        source_chunks = data["source_id"].split(GRAPH_FIELD_SEP)
        if data.get("is_auxiliary") or not set(source_chunks) <= available_chunks:
            raise RuntimeError(f"Primary hyperedge has invalid source linkage: {edge}")
        edges.append({
            "edge_id": compute_mdhash_id(str(list(edge)), prefix="rel-"),
            "members": list(edge),
            "weight": data["weight"],
            "source_chunk_ids": source_chunks,
            "relation_assertions": data.get("relation_assertions", []),
        })
    return {
        "nodes": [{"id": node, "type": ontology[node]["type"]} for node in nodes],
        "hyperedges": edges,
    }
