import json
from statistics import mean, quantiles

from app.catalog import FAMILIES
from app.retrieval.pipeline import MODES, search

PARAPHRASES = (
    "clip to stop the side panel rattling", "small feet for the bottom of the recorder",
    "drive pulley needs a new belt", "rubber idler to wind the cassette",
    "eject spring for the cassette", "roller that presses on the moving tape",
)


def questions(parts, split):
    for model in FAMILIES:
        if split != "all" and (model == "HX-9") != (split == "holdout"):
            continue
        items = [p for p in parts if p.model == model]
        for i in (0, 9, 13, 17, 21, 28):
            part = items[i]
            yield "code", part.code, None, part
        for i, question in zip((0, 1, 4, 5, 8, 9), PARAPHRASES, strict=True):
            yield "paraphrase", question, model, items[i]
        for i in (0, 12, 20, 36):
            part = items[i]
            yield "compatibility", part.description, model, part


def row_metrics(context, delivered, expected):
    relevance = {expected.code: 2}
    if expected.successor:
        relevance[expected.successor] = 1
    ranking = [p.code for p in delivered]
    first = next((i for i, code in enumerate(ranking, 1) if code in relevance), None)
    import math

    def dcg(grades):
        return sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))

    return {"recall": len(set(context) & relevance.keys()) / len(relevance),
            "top1": float(bool(ranking) and ranking[0] == expected.code),
            "mrr": 1 / first if first else 0,
            "ndcg": dcg([relevance.get(code, 0) for code in ranking]) / dcg(
                sorted(relevance.values(), reverse=True)[:len(delivered)] or [2])}


def compare(parts, dense, reranker, split, options):
    result = {}
    for mode in MODES:
        rows = []
        for group, query, allowed, expected in questions(parts, split):
            ranked = search(query, parts, dense, reranker, model=allowed, mode=mode, **options)
            assert all(allowed is None or p.model == allowed for p in ranked["parts"])
            rows.append({"group": group, "question": query, "expected": expected.code,
                         "candidate_codes": ranked["candidates"], "ranked": [p.code for p in ranked["parts"]],
                         "degraded": ranked["degraded"], "ms": ranked["ms"],
                         **row_metrics(ranked["candidates"], ranked["parts"], expected)})
        summary = {}
        for group in ("all", "code", "paraphrase", "compatibility"):
            sample = [r for r in rows if group == "all" or r["group"] == group]
            valid = [r for r in sample if not r["degraded"]]
            summary[group] = {"count": len(sample), "degraded": len(sample) - len(valid)}
            if valid:
                summary[group].update({key: round(mean(r[key] for r in valid), 4)
                                       for key in ("recall", "top1", "mrr", "ndcg")})
                summary[group]["p95_ms"] = {
                    key: round(quantiles([r["ms"][key] for r in valid], n=20, method="inclusive")[18], 3)
                    if len(valid) > 1 else valid[0]["ms"][key] for key in valid[0]["ms"]}
        result[mode] = {"summary": summary, "cases": rows}
    return result


def save(report, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
