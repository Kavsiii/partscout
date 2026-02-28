import re

from rank_bm25 import BM25Okapi


def tokens(text):
    chunks = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.casefold())
    result = []
    for piece in chunks:
        compact = piece.replace("-", "").replace("_", "")
        result.append(compact)
        if compact != piece:
            result.extend(re.split("[-_]", piece))
    return result


def bm25(question, parts, limit):
    if not parts:
        return []
    scores = BM25Okapi([tokens(part.index_text) for part in parts]).get_scores(tokens(question))
    return [part.code for _, part in sorted(zip(scores, parts, strict=True),
                                           key=lambda item: (-item[0], item[1].code))[:limit]]
