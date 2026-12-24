"""Panel B. Change one selection decision at a time on a shared pool."""

from copy import deepcopy

from hyperrag.operate import _apply_retrieval_budget_and_rerank

VARIANTS = ("no-service-filter", "no-text-rerank", "no-edge-rerank", "no-all", "full")


def original_text_order(raw, eligible, limit):
    """Preserve channel quotas and use merge order within the eligible set."""
    allowed = {item["storage_chunk_id"] for item in eligible}
    pool = [item for item in raw if item["storage_chunk_id"] in allowed]
    if len(pool) != len(allowed):
        raise ValueError("Missing or duplicate eligible text chunks.")
    selected = set()
    for channel in ("edge", "node"):
        options = [item for item in pool if channel in item["retrieval_channels"]
                   and item["storage_chunk_id"] not in selected]
        if options and len(selected) < limit:
            first = next((x for x in options if len(x["retrieval_channels"]) == 1), options[0])
            selected.add(first["storage_chunk_id"])
    for item in pool:
        if len(selected) >= limit:
            break
        selected.add(item["storage_chunk_id"])
    return [item for item in pool if item["storage_chunk_id"] in selected]


def select(variant, query, raw, config):
    cfg = dict(config, skip_text_service_gate=variant in ("no-service-filter", "no-all"))
    rank = _apply_retrieval_budget_and_rerank
    result = rank(query, deepcopy(raw), cfg)
    no_text = variant in ("no-text-rerank", "no-all", "initial")
    no_edge = variant in ("no-edge-rerank", "no-all", "initial")
    if no_text or no_edge:
        budget = cfg["retrieval_evidence_budget"]
        cap = max(budget, len(raw["text_units"]), len(raw["hyperedges"]))
        eligible = rank(query, deepcopy(raw), dict(cfg, retrieval_evidence_budget=cap))
        if no_text:
            result["text_units"] = original_text_order(raw["text_units"], eligible["text_units"], budget)
        if no_edge:
            initial = sorted(eligible["hyperedges"], key=lambda e: e["initial_retrieval_rank"])
            result["hyperedges"] = initial[:2 * budget]
    return result
