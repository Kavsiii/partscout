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
