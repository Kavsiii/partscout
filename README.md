# PartScout

PartScout is a parts search for a cassette-deck repair bench. A technician can type an exact part code, a code with the punctuation missing, or a plain description of what the part does, and get the three most likely parts for the deck on the bench. Deck compatibility is applied before anything is ranked, so a strong text match from the wrong model never appears.

## Purpose

Repair parts catalogs are hard to search for two opposite reasons. Part codes are near-identical strings: `CR-481B` fits the NC-70 deck and `CR-418B` fits the DR-24, and a search that treats them as similar sends the technician to the wrong bin. Descriptions are the opposite problem. A technician holding a broken plastic piece types "clip to stop the side panel rattling", while the catalog says "spring clip that holds the side panel". Keyword search handles the first case and misses the second. Embedding search handles the second and blurs the first.

I built PartScout for a small repair shop working across three deck families (NC-70, DR-24 and HX-9). The target user is a bench technician who knows which deck is open in front of them and wants the right part in the top three results, whether they start from a code on an old invoice or from a description of the broken piece. Some parts have been superseded, so the catalog also records a compatible successor for those parts. The successor is a useful answer, but a weaker one than the exact part.

The project compares five ranking modes on the same catalog, filters and questions, and keeps the deck that was held out of all design work as the test set.

## Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- Network access on first use of dense search. Chroma downloads the ONNX build of `all-MiniLM-L6-v2` and caches it under `~/.cache/chroma`.
- For cross-encoder reranking, the extra packages in [`requirements-models.txt`](backend/requirements-models.txt) (`sentence-transformers` 5.x, which pulls in PyTorch) and a one-time download of the configured checkpoint from Hugging Face. The default is `BAAI/bge-reranker-base`. Without these, the rerank modes still run and mark their results as degraded.
- No API keys. Everything runs locally on CPU.

Settings come from a `.env` file at the repository root (copy [`.env.example`](.env.example)). The CLI flags `--candidates` and `--display` override the first two.

| Variable | Default | Meaning |
|---|---|---|
| `CANDIDATE_K` | `10` | Shortlist size taken from each first-stage ranker and passed to the reranker. |
| `DISPLAY_K` | `3` | Number of parts shown to the technician. |
| `RRF_K` | `60` | Damping constant for reciprocal rank fusion. |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder checkpoint. |

## Architecture

Project type: Hybrid search. It filters the catalog to the deck being repaired, then combines keyword search (BM25) with meaning-based vector search (MiniLM), merges the two rankings, and reranks the shortlist with a cross-encoder, so both exact part codes and plain descriptions can find the right part.

```
question + deck model (+ optional assembly)
   │
   ▼
compatibility filter ── keep only parts for this deck (and assembly) ─────────────┐
   │                                                                                │
   ├─▶ BM25 over identifier-aware tokens ──── top CANDIDATE_K codes ──┐             │
   │                                                                   ├─▶ RRF ──▶ shortlist
   └─▶ MiniLM query vector → Chroma cosine, where code ∈ allowed ─────┘     (rank only)
                                                                                   │
                                                          cross-encoder (query, part text)
                                                          stable re-sort; on failure keep
                                                          shortlist order and set degraded
                                                                                   │
                                                                                   ▼
                                                                          top DISPLAY_K parts
```

### Catalog

[`catalog.py`](backend/app/catalog.py) generates 120 parts: three deck families, ten assemblies each (housing, drive, transport, display, power, audio, deck, boards, mechanism, controls) and four parts per assembly. Every part has a code, an alias with the hyphen removed, an assembly, a description and its deck model. The text that gets indexed joins all five fields. Two codes are deliberate near-twins: the first housing part is `CR-481B` on the NC-70 and `CR-418B` on the DR-24. From the transport assembly onward, the first part of each assembly lists a successor part. The whole catalog is hashed with SHA-256, and that digest names the Chroma collection, so a catalog change always builds a fresh index.

### Lexical ranking

[`lexical.py`](backend/app/retrieval/lexical.py) tokenizes with a pattern that keeps hyphenated and underscored runs together. For each run it emits the compact form first (`cr481b`) and then the separate pieces (`cr`, `481b`). The compact token is what lets `CR481B`, `cr-481b` and `CR-481B` all meet on the same term, while `cr418b` stays a different term. BM25 (`rank-bm25`'s `BM25Okapi`) is built over only the parts that passed the compatibility filter, and ties are broken by code so the output is deterministic.

### Dense ranking

[`dense.py`](backend/app/retrieval/dense.py) embeds each part's index text with MiniLM into an ephemeral Chroma collection using cosine HNSW. A query embeds the question once and asks Chroma for the nearest parts with a `where` filter of `code ∈ allowed`, so the filter is applied inside the vector search rather than after it. The class also has an `exact` method that scores the same embeddings with a full NumPy cosine scan, which the `smoke` command uses to check that HNSW returned the true top five.

### Fusion and reranking

[`pipeline.py`](backend/app/retrieval/pipeline.py) runs one of five modes: `dense`, `bm25`, `rrf`, `dense-rerank` and `rrf-rerank`. Reciprocal rank fusion adds `1 / (RRF_K + rank)` for each list a code appears in and sorts by the sum, so it never compares a cosine score with a BM25 score. The rerank modes pass the shortlist to a `sentence-transformers` `CrossEncoder` (max length 160 tokens) that reads the question and each part's text together. Each call returns the displayed parts, the first-stage candidate list, both raw rankings, a `degraded` flag and per-stage timings for BM25, query encoding, the vector search and reranking.

### Benchmark

[`benchmark.py`](backend/app/benchmark.py) asks 16 questions per deck: six exact-code lookups, six paraphrased descriptions and four compatibility checks that use a part's own description with the deck filter applied. The NC-70 and DR-24 questions (32) are for calibration. The HX-9 questions (16) are the holdout. Each row records recall of the expected part (and successor, if any) in the shortlist, whether the expected part is first, reciprocal rank and nDCG with graded relevance (2 for the exact part, 1 for its successor).

## The hard parts and how I solved them

| Hard part | How I solved it |
|---|---|
| Part codes are near-twins. Stripping punctuation turns `CR-481B` into `cr 481b`, and the shared `cr` piece makes `CR-418B` look like a partial match. Dense search fares worse: on the HX-9 holdout, MiniLM put the exact code first in 0 of 6 code lookups, and in the NC-70 smoke check it ranked `CR-481B` second for the query `CR-481B`. | The tokenizer keeps the whole normalized code as its own token before adding the pieces. An exact or alias query matches that compact token, which only one part has, and BM25's IDF weights it heavily. Tests assert that `cr481b` and `CR-418B` each return their own part first. |
| A strong text match can belong to the wrong deck. "Spring clip for the side panel" is equally true of three decks, and showing a DR-24 part to someone working on an NC-70 is the failure the technician cares about most. | Compatibility is a hard filter applied before candidate selection in every mode. BM25 is built over the allowed parts only, Chroma receives a `code ∈ allowed` filter, and the reranker can only reorder what survived. The benchmark asserts that no displayed part comes from another deck, and a test searches for the DR-24 code `CR-418B` with the NC-70 filter and checks that it never enters the candidate list. |
| Cosine similarities and BM25 scores live on different scales, so adding or averaging them lets one ranker dominate depending on the query. | I fuse by position with reciprocal rank fusion and a damping constant of 60. Duplicates inside one list are removed before scoring, and ties sort by code so a run is reproducible. A test pins the fused order for a small example. |
| Fusion alone can hurt exact-code lookups. When dense search puts unrelated parts at the top, those parts still earn RRF points and push the BM25 winner down. On the holdout, plain RRF put the requested part first in only 2 of 6 code lookups, against 6 of 6 for BM25. | I rerank the fused shortlist with a cross-encoder that scores the question and the part text together. With it, the fused pipeline returned to 6 of 6 on codes and kept most of fusion's gain on paraphrases (5 of 6 first). |
| A reranker that scores two candidates equally should not shuffle them, or results change between runs for no reason. | The rerank step sorts candidate indexes by score with Python's stable sort, so equal scores keep the shortlist order. A test feeds a reranker that returns all zeros and checks the output equals the first three candidates. |
| The cross-encoder can be missing: the optional packages are not installed, the weights did not download, or the model raises at runtime. | `Reranker` catches import and load errors once and stores the message. If scoring fails, `search` returns the first-stage order and sets `degraded: true` instead of failing the request. The benchmark counts degraded rows separately and excludes them from that mode's metric denominator, so a missing model cannot be mistaken for a bad one. |
| Approximate nearest-neighbour search can miss true neighbours, and a filtered HNSW query over a small allowed set is the case where that is most likely. | The `smoke` command runs the same NC-70 query through Chroma and through an exact NumPy cosine scan over the stored embeddings and reports their overlap. On the last run the two top-five lists were identical (recall 1.0). |
| A superseded part is a partly correct answer. Scoring it as a miss undercounts a useful result, and scoring it as a hit hides the difference. | The metrics use graded relevance: 2 for the exact part and 1 for its listed successor. nDCG gives partial credit, recall counts both, and top-1 only counts the exact part. A test checks that a successor-only result scores recall 0.5, top-1 0 and an nDCG strictly between 0 and 1. |

## Evals & results

### Holdout comparison

This is a real run over all 16 HX-9 holdout queries with MiniLM embeddings and the downloaded `BAAI/bge-reranker-base` cross-encoder, candidate shortlist 10 and display 3. No run was degraded. The HX-9 family is held out of calibration.

| Mode | Top-1 requested part | MRR | nDCG | Shortlist recall |
|---|---:|---:|---:|---:|
| Dense | 8/16 | 0.594 | 0.605 | 0.813 |
| BM25 | 14/16 | 0.927 | 0.891 | 0.844 |
| RRF | 12/16 | 0.781 | 0.746 | 0.875 |
| Dense + reranker | 13/16 | 0.844 | 0.813 | 0.813 |
| RRF + reranker | 15/16 | 0.969 | 0.927 | 0.875 |

RRF plus reranking put the requested part first for 15 of 16 queries, one more than BM25, with the best MRR, nDCG and shortlist recall of the five modes.

### Where each mode wins

MRR by question type on the same run:

| Question type | Dense | BM25 | RRF | Dense + rerank | RRF + rerank |
|---|---:|---:|---:|---:|---:|
| Exact code (6) | 0.111 | 1.000 | 0.417 | 0.667 | 1.000 |
| Paraphrase (6) | 0.806 | 0.806 | 1.000 | 0.917 | 0.917 |
| Compatibility (4) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

The breakdown explains the headline table. Dense search almost never finds a code: for `HX-110A` its top three were `HX-164C`, `HX-175A` and `HX-125C`. BM25 is perfect on codes and misses two paraphrases ("small feet for the bottom of the recorder" and "rubber idler to wind the cassette") where the technician's words do not overlap with the catalog's. RRF fixes every paraphrase and breaks four code lookups. The cross-encoder over the fused shortlist recovers all six codes and keeps five of six paraphrases. Its one miss on the holdout was "eject spring for the cassette", where it placed the expected `HX-136A` second.

### Latency

p95 per-stage timing on the same CPU run, in milliseconds:

| Mode | Query encoding | Vector search | BM25 | Rerank |
|---|---:|---:|---:|---:|
| Dense | 8.8 | 8.5 | 0 | 0 |
| BM25 | 0 | 0 | 0.5 | 0 |
| RRF + reranker | 8.3 | 3.6 | 0.5 | 32.7 |

Loading the embedding model and the cross-encoder took about 6.0 seconds cold before the first query. The reranker is the most expensive stage per query, and it is the stage that recovers the code lookups that fusion loses.

### Fixture path

`--fixture` swaps MiniLM and the cross-encoder for deterministic token-overlap scorers so every code path runs without downloads. Fixture numbers describe the test pipeline only, and I do not report them as model results.

### Tests

Six tests run in under a second with the fixture scorers: 120 unique codes, alias and near-twin resolution through BM25, the compatibility filter in all five modes, RRF order, the benchmark split (48 questions in total, holdout all HX-9), stable order on reranker ties, empty-assembly and degraded paths, and graded credit for a successor part.

```sh
cd backend
uv run python -m pytest -q          # 6 passed
```

## Usage

Set up from `backend/`:

```sh
cd backend
uv venv --python 3.12
uv pip install -r requirements.txt -r requirements-dev.txt
uv pip install -r requirements-models.txt      # only for the rerank modes
```

Search by code, by alias or by description. The default mode is `rrf-rerank`, and `--model` applies the deck filter:

```sh
uv run python -m app.main search "CR-481B" --model NC-70
uv run python -m app.main search "cr481b" --model NC-70 --mode bm25
uv run python -m app.main search "clip to stop the side panel rattling" --model NC-70 --mode rrf
uv run python -m app.main search "belt" --model DR-24 --assembly drive
```

Without `--trace` the output is the displayed parts and the `degraded` flag:

```json
{
  "parts": [
    {"code": "CR-481B", "aliases": ["CR481B"], "assembly": "housing",
     "description": "spring clip that holds the side panel", "model": "NC-70", "successor": null},
    ...
  ],
  "degraded": false
}
```

Add `--trace` to see the BM25 list, the dense list, the shortlist the reranker received and per-stage milliseconds. `--candidates` and `--display` change the shortlist and result sizes (display must be between 1 and the candidate count, and the candidate count at most 120).

Check the vector index against an exact scan:

```sh
uv run python -m app.main smoke
```

Run the comparison:

```sh
uv run python -m app.main compare --split holdout             # real models
uv run python -m app.main compare --split calibration
uv run python -m app.main compare --split holdout --fixture   # no downloads, test scorers
```

`compare` prints a summary per mode and question type and writes `output/ranks.json` at the repository root with every query's candidate codes, final ranking, metrics, degraded flag and per-stage timings, plus the cold-start time and the catalog digest.
