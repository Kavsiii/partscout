from app.benchmark import questions
from app.catalog import catalog
from app.retrieval.dense import Dense
from app.retrieval.lexical import bm25, tokens
from app.retrieval.pipeline import MODES, Reranker, fuse, search


def test_alias_and_near_twin():
    parts = catalog()
    assert len(parts) == len({p.code for p in parts}) == 120
    assert tokens("CR-481B")[0] == tokens("cr481b")[0]
    assert bm25("cr481b", parts, 3)[0] == "CR-481B"
    assert bm25("CR-418B", parts, 3)[0] == "CR-418B"


def test_each_arm_applies_compatibility_first():
    parts = catalog()
    dense = Dense(parts, fixture=True)
    reranker = Reranker("", fixture=True)
    for mode in MODES:
        result = search("CR-418B", parts, dense, reranker, model="NC-70", mode=mode)
        assert result["parts"] and all(p.model == "NC-70" for p in result["parts"])
        assert "CR-418B" not in result["candidates"]


def test_guard_and_fusion():
    assert fuse(["A", "B"], ["B", "C"], 60) == ["B", "A", "C"]
    assert len(list(questions(catalog(), "all"))) == 48
    assert all(row[-1].model == "HX-9" for row in questions(catalog(), "holdout"))
