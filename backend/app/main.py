import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from app.catalog import FAMILIES, catalog
from app.retrieval.dense import Dense
from app.retrieval.pipeline import MODES, Reranker, search

ROOT = Path(__file__).resolve().parents[2]


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "compare", "smoke"):
        command = cmds.add_parser(name)
        command.add_argument("--fixture", action="store_true")
        command.add_argument("--candidates", type=int, default=int(os.getenv("CANDIDATE_K", "10")))
        command.add_argument("--display", type=int, default=int(os.getenv("DISPLAY_K", "3")))
    query = cmds.choices["search"]
    query.add_argument("question")
    query.add_argument("--model", choices=FAMILIES)
    query.add_argument("--assembly")
    query.add_argument("--mode", choices=MODES, default="rrf-rerank")
    query.add_argument("--trace", action="store_true")
    cmds.choices["compare"].add_argument("--split", choices=["all", "calibration", "holdout"], default="all")
    args = parser.parse_args()
    parts = catalog()
    started = perf_counter()
    dense = Dense(parts, fixture=args.fixture)
    needs_rerank = args.command == "compare" or getattr(args, "mode", "").endswith("rerank")
    reranker = Reranker(os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"), fixture=args.fixture) if needs_rerank else None
    cold_ms = round((perf_counter() - started) * 1000, 2)
    options = {"candidates": args.candidates, "display": args.display,
               "damping": int(os.getenv("RRF_K", "60"))}
    try:
        if args.command == "smoke":
            codes = [p.code for p in parts if p.model == "NC-70"]
            actual, _, _ = dense.query("CR-481B", codes, 5)
            exact = dense.exact("CR-481B", codes, 5)
            print(json.dumps({"index": dense.version, "cold_ms": cold_ms, "index_top5": actual,
                              "exact_top5": exact, "recall": len(set(actual) & set(exact)) / 5}, indent=2))
        elif args.command == "search":
            result = search(args.question, parts, dense, reranker, mode=args.mode,
                            model=args.model, assembly=args.assembly, **options)
            result["parts"] = [asdict(part) for part in result["parts"]]
            if not args.trace:
                result = {key: result[key] for key in ("parts", "degraded")}
            print(json.dumps(result, indent=2))
        else:
            from app.benchmark import compare, save

            report = compare(parts, dense, reranker, args.split, options)
            target = ROOT / "output/ranks.json"
            save({"fixture": args.fixture, "cold_ms": cold_ms, "index": dense.version, "results": report}, target)
            print(json.dumps({mode: values["summary"] for mode, values in report.items()}, indent=2))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
