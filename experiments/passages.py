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
