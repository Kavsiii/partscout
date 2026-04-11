# PartScout

At a cassette-deck repair bench, a near-match part number can send you to the wrong bin. Sometimes the only clue is a description of what the part does. PartScout searches both ways and applies deck compatibility before ranking.

## Architecture

~~~text
120 catalog parts -> BM25 + MiniLM/Chroma
filtered candidates -> reciprocal rank fusion -> optional cross-encoder -> three parts
~~~

Python 3.12 runs the CLI. It uses rank-bm25 for code lookup, Chroma and MiniLM for dense search, and Sentence Transformers for reranking. The comparison includes dense, BM25, rank fusion, and both reranked variants. All modes share the catalogue and compatibility filters.

## Setup

~~~sh
cd backend
uv venv --python 3.12
uv pip install -r requirements.txt -r requirements-dev.txt
~~~

Dense search downloads MiniLM on its first run. For cross-encoder ranking, install `uv pip install -r requirements-models.txt`, then allow the configured checkpoint to download. `--fixture` exercises every path with local, deterministic scorers. The fixture numbers describe the test pipeline. Run without that flag to evaluate the models.

## Usage

~~~sh
uv run python -m app.main search "CR-481B" --model NC-70 --trace
uv run python -m app.main search "clip to stop the side panel rattling" --model NC-70 --mode rrf
uv run python -m app.main smoke
uv run python -m app.main compare --split holdout --fixture
uv run python -m pytest -q
~~~

`compare` writes per-query ranks and per-stage timing to `output/ranks.json`. The HX-9 family is held out of calibration. An unavailable cross-encoder is marked as degraded and excluded from that arm's metric denominator.
