"""Optional post-retrieval passage selection for English queries, independent of labels."""
import re

from hyperrag.operate import _match_tokens


def query_term_gain(query, passages):
    """Return retained positions, preserving the caller's original evidence order.

    Keep the first passage and any passage adding a previously uncovered query
    token. Do not prune on missing lexical support or on non-English scripts.
    This uses the project's lightweight lexical normalization, not entailment.
    """
    if not isinstance(query, str) or any(not isinstance(s, str) for s in passages):
        raise ValueError("Expected a query and plain text passages")
    all_positions = list(range(len(passages)))
    if not re.search("[a-zA-Z]", query) or any(c.isalpha() and not c.isascii() for c in query):
        return all_positions
    terms = _match_tokens(query)
    matches = [terms & _match_tokens(text) for text in passages]
    if not any(matches):
        return all_positions
    covered = set()
    kept = []
    for i, words in enumerate(matches):
        if i == 0 or words - covered:
            kept.append(i)
            covered.update(words)
    return kept


def restrict_onto_evidence(evidence, positions):
    """Restrict a V3.5 Onto generation pack, preserving provenance.

    Only return the four inputs used by the V3.5 generation runner. Never
    forward summaries or predictions formed from the unfiltered package.
    """
    chunks = evidence["source_chunks"]
    if list(positions) != sorted(set(positions)) or any(i < 0 or i >= len(chunks) for i in positions):
        raise ValueError("Expected unique original positions in order")
    selected = [chunks[i] for i in positions]
    active = {c["chunk_id"] for c in selected}
    original = {c["chunk_id"] for c in chunks}
    if len(original) != len(chunks):
        raise ValueError("Ambiguous chunk IDs")
    edges = []
    supported = {cid for c in selected for cid in c["mentioned_ontology_concepts"]}
    for e in evidence["reranked_hyperedges"]:
        sources = e["source_chunk_ids"]
        if not sources or not set(sources) <= original:
            raise ValueError("Unresolved edge provenance")
        remaining = [s for s in sources if s in active]
        if not remaining:
            continue
        if remaining != sources:
            # Grounding and assertions can be source-specific. The V3.5
            # graph audited here has one source per edge.
            raise ValueError("Recompute grounding for a partially retained multi-source edge")
        edges.append(e)
        supported.update(e["members"])
    return dict(query_concepts=evidence["query_concepts"], source_chunks=selected,
                retrieved_nodes=[v for v in evidence["retrieved_nodes"] if v["id"] in supported],
                reranked_hyperedges=edges)
