def test_reranker_keeps_the_original_order_on_ties():
    from app.catalog import catalog
    from app.retrieval.dense import Dense
    from app.retrieval.pipeline import search

    parts = catalog()
    dense = Dense(parts, fixture=True)
    class Ties:
        def score(self, question, candidates):
            return [0] * len(candidates)
    result = search("spring clip side panel", parts, dense, Ties(), mode="rrf-rerank")
    assert [part.code for part in result["parts"]] == result["candidates"][:3]


def test_empty_assembly_and_degraded_ranking():
    from app.catalog import catalog
    from app.retrieval.dense import Dense
    from app.retrieval.pipeline import search

    parts = catalog()
    dense = Dense(parts, fixture=True)
    class Unavailable:
        def score(self, *_):
            raise RuntimeError("down")
    missing = search("unknown assembly", parts, dense, Unavailable(), assembly="missing")
    degraded = search("drive belt", parts, dense, Unavailable())
    assert not missing["parts"] and not missing["degraded"]
    assert degraded["degraded"] and [part.code for part in degraded["parts"]] == degraded["candidates"][:3]


def test_a_compatible_successor_has_partial_credit():
    from app.benchmark import row_metrics
    from app.catalog import catalog

    parts = catalog()
    expected = next(part for part in parts if part.successor)
    successor = next(part for part in parts if part.code == expected.successor)
    report = row_metrics([successor.code], [successor], expected)
    assert report["recall"] == .5 and report["top1"] == 0
    assert 0 < report["ndcg"] < 1
