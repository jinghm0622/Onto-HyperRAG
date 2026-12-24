"""Aggregate source, node and source-scoped hyperedge retrieval metrics."""

from math import log2

from experiments.metrics import ratio


def score(rows, references, edge_references=None):
    hits = returned = required = complete = sourced = hard_ok = hard_n = 0
    nodes = node_hits = edge_hits = edges = edge_n = 0
    ndcg = 0.0
    for row in rows:
        key = row["id"]
        ref = references[key]
        gold = set(ref["gold_context_ids"])
        found = set(row["sources"])
        if gold:
            sourced += 1
            required += len(gold)
            returned += len(found)
            hits += len(gold & found)
            complete += gold <= found
            if ref["complexity"].lower() == "hard":
                hard_n += 1
                hard_ok += gold <= found
        concepts = set(ref["gold_concepts"])
        nodes += len(concepts)
        node_hits += len(concepts.intersection(row["nodes"]))
        if edge_references is None:
            continue
        expected = {(e["source_context_id"], tuple(sorted(set(e["members"]))))
                    for e in edge_references[key]["expected_edges"]}
        if not expected:
            continue
        edge_n += 1
        edges += len(expected)
        matched = set()
        gain = 0.0
        for i, edge in enumerate(row["edges"][:10]):
            pairs = {(s, tuple(edge["members"])) for s in edge["sources"]}
            relevant = (pairs & expected) - matched
            if relevant:
                gain += 1 / log2(i + 2)
                matched.update(relevant)
        edge_hits += len(matched)
        ndcg += gain / sum(1 / log2(i + 2) for i in range(min(10, len(expected))))
    return {"HNR": ratio(node_hits, nodes), "EP": ratio(hits, returned),
            "ER": ratio(hits, required), "CER": ratio(complete, sourced),
            "Hard CER": ratio(hard_ok, hard_n), "HC@10": ratio(edge_hits, edges),
            "nDCG@10": ratio(ndcg, edge_n), "source_intents": sourced,
            "hard_source_intents": hard_n, "edge_intents": edge_n}
