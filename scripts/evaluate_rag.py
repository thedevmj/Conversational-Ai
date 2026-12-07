"""Evaluate RAG embedding retrieval quality (baseline vs fine-tuned model).

Measures Recall@1, Recall@3, and MRR on held-out intent queries against the
intent-answer corpus built from the train split (same split as training).

Examples:
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --model models/rag-embedder
    python scripts/evaluate_rag.py --baseline sentence-transformers/all-MiniLM-L6-v2 --model models/rag-embedder --json reports/rag-eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import DEFAULT_DATASETS, load_intents  # noqa: E402
from src.evaluation import stratified_split  # noqa: E402

# Import helpers without requiring scripts to be a package.
import importlib.util as _importlib_util, sys as _sys
_spec = _importlib_util.spec_from_file_location("train_rag_embeddings", ROOT / "scripts" / "train_rag_embeddings.py")
_mod = _importlib_util.module_from_spec(_spec)
assert _spec and _spec.loader
_sys.modules[_spec.name] = _mod  # needed for dataclasses on Python 3.14
_spec.loader.exec_module(_mod)
build_corpus = _mod.build_corpus
build_eval_queries = _mod.build_eval_queries
evaluate_retrieval = _mod.evaluate_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--baseline", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model", default=None, help="Fine-tuned model path/name to evaluate")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    intents = load_intents(args.dataset or DEFAULT_DATASETS)
    train_intents, test_intents, _, _ = stratified_split(intents, test_size=args.test_size, seed=args.seed)
    corpus = build_corpus(train_intents)
    queries = build_eval_queries(test_intents)

    result: dict = {
        "corpus_chunks": len(corpus),
        "eval_queries": len(queries),
        "test_size": args.test_size,
        "seed": args.seed,
    }

    baseline_model = SentenceTransformer(args.baseline)
    result["baseline_model"] = args.baseline
    result["baseline"] = evaluate_retrieval(baseline_model, corpus, queries, top_k=3)
    print("Baseline:", json.dumps(result["baseline"], indent=2))

    if args.model:
        tuned_model = SentenceTransformer(args.model)
        result["model"] = args.model
        result["fine_tuned"] = evaluate_retrieval(tuned_model, corpus, queries, top_k=3)
        print("Fine-tuned:", json.dumps(result["fine_tuned"], indent=2))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"JSON report written to {args.json}")


if __name__ == "__main__":
    main()
