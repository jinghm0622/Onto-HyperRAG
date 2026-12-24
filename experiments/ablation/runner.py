"""Run retrieval once per query and channel. No translation, labels or scoring here."""

from hyperrag.__main__ import open_index
from hyperrag.ontology import cache_fixed_ontology
from hyperrag.evidence import prepare_translation_evidence
from experiments.passages import query_term_gain
from .retrieval_architecture import QueryPool
from .archive import archived_index


def trace(question, pack, seeds, filtered):
    chunks = pack["source_chunks"]
    if filtered:
        keep = query_term_gain(question["question"], [s["text"] for s in chunks])
        chunks = [chunks[i] for i in keep]
    source = {s["chunk_id"]: s["source_context_id"] for s in chunks}
    edges = []
    for edge in pack["reranked_hyperedges"][:10]:
        links = sorted({source[k] for k in edge["source_chunk_ids"] if k in source})
        if links:
            edges.append({"members": sorted(edge["members"]), "sources": links})
    return {"id": question["id"], "node_seeds": seeds[0], "edge_seeds": seeds[1],
            "nodes": [n["id"] for n in pack["retrieved_nodes"]],
            "sources": list(dict.fromkeys(source.values())), "edges": edges}


async def run(args, variants, questions):
    traces = {v: [] for v in variants}
    opener = archived_index if args.archive else open_index
    async with opener(args) as (rag, profile, *_):
        settings = profile["deployment_defaults"]
        with cache_fixed_ontology(rag.ontology):
            for item in questions:
                pool = QueryPool(rag, matched=args.matched, k10=args.k10)
                for variant in variants:
                    pool.variant = variant
                    pack = await prepare_translation_evidence(pool, item["question"], profile)
                    traces[variant].append(trace(item, pack, pool.seeds, args.filter == "term_gain"))
        encoder = "cached_v35" if args.archive else ("online" if args.online else "local_hash")
        counts = {name: {"intents_with_sources": sum(bool(row["sources"]) for row in rows),
                         "intents_with_edges": sum(bool(row["edges"]) for row in rows)}
                  for name, rows in traces.items()}
        return {"encoder": encoder, "coverage_counts": counts,
                "threshold": settings["cosine_threshold"], "per_channel_k": 5 if args.k10 else settings["top_k_per_channel"],
                "k10": args.k10, "matched": args.matched or args.k10, "filter": args.filter, "intents": len(questions),
                "variants": list(variants)}, traces
