from collections import defaultdict
from time import perf_counter

from app.retrieval.lexical import bm25, tokens

MODES = ("dense", "bm25", "rrf", "dense-rerank", "rrf-rerank")


def fuse(first, second, damping):
    scores = defaultdict(float)
    for ranks in (first, second):
        for rank, code in enumerate(dict.fromkeys(ranks), 1):
            scores[code] += 1 / (damping + rank)
    return sorted(scores, key=lambda code: (-scores[code], code))


class Reranker:
    def __init__(self, checkpoint, fixture=False):
        self.model = None
        self.fixture = fixture
        self.error = None
        if not fixture:
            try:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(checkpoint, max_length=160)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                self.error = str(exc).splitlines()[0]

    def score(self, question, candidates):
        if self.fixture:
            query = set(tokens(question))
            return [len(query.intersection(tokens(part.index_text))) for part in candidates]
        if self.model is None:
            raise RuntimeError("Cross-encoder unavailable. Check requirements-models.txt and weights.")
        return self.model.predict([(question, part.index_text) for part in candidates])


def search(question, parts, dense, reranker, *, mode="rrf-rerank", model=None, assembly=None,
           candidates=10, display=3, damping=60):
    if not question.strip() or not 1 <= display <= candidates <= 120 or damping < 1 or mode not in MODES:
        raise ValueError("Give a question and valid display, candidate and ranking settings.")
    selected = {p.code: p for p in parts if (model is None or p.model == model)
                and (assembly is None or p.assembly == assembly)}
    clock = perf_counter()
    lexical = bm25(question, list(selected.values()), candidates) if mode in {"bm25", "rrf", "rrf-rerank"} else []
    bm25_ms = (perf_counter() - clock) * 1000
    vector, encode_ms, dense_ms = dense.query(question, list(selected), candidates) if mode != "bm25" else ([], 0, 0)
    ranks = vector if mode.startswith("dense") else lexical if mode == "bm25" else fuse(vector, lexical, damping)[:candidates]
    initial = ranks
    clock = perf_counter()
    degraded = False
    if ranks and mode.endswith("rerank"):
        try:
            scores = reranker.score(question, [selected[code] for code in ranks])
            order = sorted(range(len(ranks)), key=lambda index: -scores[index])
            ranks = [ranks[index] for index in order]
        except (OSError, RuntimeError, ValueError):
            degraded = True
    return {"parts": [selected[code] for code in ranks[:display]],
            "candidates": initial, "bm25": lexical, "dense": vector, "degraded": degraded,
            "ms": {"bm25": bm25_ms, "encode": encode_ms, "dense": dense_ms,
                   "rerank": (perf_counter() - clock) * 1000 if mode.endswith("rerank") else 0}}
