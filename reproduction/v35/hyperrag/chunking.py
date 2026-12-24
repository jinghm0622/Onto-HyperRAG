"""Optional sentence-aware splitting of a single source document."""

import re

from .utils import tiktoken


# Periods inside decimal thresholds, addresses and version numbers are not stops.
_STOP = re.compile(
    r"""[。！？]+[”’」』）"']*|[.!?]+[”’"')\]]*(?=\s|$)|\n[ \t]*\n"""
)
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|fig|eq|sec|vs|dr|mr|mrs)\.$", re.I)


def _sentences(text):
    start = 0
    for stop in _STOP.finditer(text):
        if stop.group() == "." and _ABBREVIATION.search(text, start, stop.end()):
            continue
        yield text[start:stop.end()]
        start = stop.end()
    if start < len(text):
        yield text[start:]


def _long_sentence(tokens, encoder, limit):
    """Split an oversized sentence without decoding partial UTF-8 characters."""
    start = 0
    while start < len(tokens):
        end = min(start + limit, len(tokens))
        while end > start:
            try:
                part = encoder.decode(tokens[start:end], errors="strict").strip()
            except UnicodeDecodeError:
                end -= 1
                continue
            if len(encoder.encode_ordinary(part)) <= limit:
                break
            end -= 1
        else:
            raise ValueError("The token limit cannot accommodate a single character.")
        if part:
            yield part
        start = end


def chunking_by_sentence(
    content: str, overlap_token_size=128, max_token_size=1024, tiktoken_model="gpt-4o"
):
    """Pack sentences greedily, reusing only a whole-sentence suffix that fits.

    Overlap is an upper bound. A sentence exceeding the hard cap is emitted
    separately in nonoverlapping token windows.
    """
    if not 0 <= overlap_token_size < max_token_size:
        raise ValueError("Expected 0 <= overlap_token_size < max_token_size.")
    if tiktoken is None:
        raise RuntimeError("Sentence chunking requires tiktoken for exact token counts.")
    encoder = tiktoken.encoding_for_model(tiktoken_model)
    chunks = []

    def count(text):
        return len(encoder.encode_ordinary(text.strip()))

    def emit(text):
        text = text.strip()
        if text:
            chunks.append({"tokens": count(text), "content": text, "chunk_order_index": len(chunks)})

    content = content.strip()
    if count(content) <= max_token_size:
        emit(content)
        return chunks

    pending = []
    for sentence in _sentences(content):
        tokens = encoder.encode_ordinary(sentence.strip())
        if len(tokens) > max_token_size:
            emit("".join(pending))
            pending = []
            for part in _long_sentence(tokens, encoder, max_token_size):
                emit(part)
            continue
        if pending and count("".join(pending) + sentence) > max_token_size:
            emit("".join(pending))
            # Reserve space for at least one new sentence before keeping a suffix.
            start = len(pending)
            while start > 0 and overlap_token_size:
                suffix = "".join(pending[start - 1:])
                if count(suffix) > overlap_token_size or count(suffix + sentence) > max_token_size:
                    break
                start -= 1
            pending = pending[start:]
        pending.append(sentence)
    emit("".join(pending))
    return chunks
