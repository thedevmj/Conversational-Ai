"""Fine-tune a sentence-transformer embedding model for local RAG retrieval.

Builds (query pattern, intent answer) positive pairs from the project's intent
datasets, then fine-tunes a bi-encoder with MultipleNegativesRankingLoss.
The resulting model can be used as RAG_MODEL (local path) for better semantic
retrieval over domain knowledge.

Examples:
    python scripts/train_rag_embeddings.py
    python scripts/train_rag_embeddings.py --base-model sentence-transformers/all-MiniLM-L6-v2 --output models/rag-embedder
    python scripts/train_rag_embeddings.py --json reports/rag-train.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import DEFAULT_DATASETS, load_intents  # noqa: E402
from src.evaluation import stratified_split  # noqa: E402


@dataclass
class RagTrainResult:
    base_model: str
    output_dir: str
    train_examples: int
    eval_queries: int
    corpus_chunks: int
    epochs: int
    batch_size: int
    seed: int
    baseline_recall_at_1: float
    baseline_recall_at_3: float
    baseline_mrr: float
    tuned_recall_at_1: float
    tuned_recall_at_3: float
    tuned_mrr: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _intent_text(intent: dict) -> str:
    responses = [str(r).strip() for r in intent.get("responses", []) if str(r).strip()]
    patterns = [str(p).strip() for p in intent.get("patterns", []) if str(p).strip()]
    answer = " ".join(responses[:2]) if responses else ""
    cues = " | ".join(patterns[:6])
    text = f"Topic: {intent['tag']}. Example questions: {cues}. Answer: {answer}".strip()
    return " ".join(text.split())


def build_examples(intents: list[dict]) -> list[InputExample]:
    examples: list[InputExample] = []
    for intent in intents:
        tag = intent.get("tag")
        if tag == "fallback":
            continue
        positive = _intent_text(intent)
        if not positive:
            continue
        for pattern in intent.get("patterns", []):
            query = str(pattern).strip()
            if not query:
                continue
            examples.append(InputExample(texts=[query, positive]))
    return examples


def build_corpus(intents: list[dict]) -> list[dict[str, str]]:
    corpus: list[dict[str, str]] = []
    for intent in intents:
        tag = intent.get("tag")
        if tag == "fallback":
            continue
        text = _intent_text(intent)
        if text:
            corpus.append({"tag": tag, "text": text})
    return corpus


def build_eval_queries(intents: list[dict]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for intent in intents:
        tag = intent.get("tag")
        if tag == "fallback":
            continue
        for pattern in intent.get("patterns", []):
            query = str(pattern).strip()
            if query:
                rows.append({"tag": tag, "query": query})
    return rows


def evaluate_retrieval(model: SentenceTransformer, corpus: list[dict[str, str]], queries: list[dict[str, str]], *, top_k: int = 3) -> dict[str, float]:
    if not corpus or not queries:
        return {"recall_at_1": 0.0, "recall_at_3": 0.0, "mrr": 0.0}
    corpus_texts = [c["text"] for c in corpus]
    corpus_tags = [c["tag"] for c in corpus]
    query_texts = [q["query"] for q in queries]
    gold_tags = [q["tag"] for q in queries]

    corpus_emb = model.encode(corpus_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    query_emb = model.encode(query_texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    scores = np.matmul(query_emb, corpus_emb.T)

    recall1 = recall3 = mrr = 0.0
    for i, gold in enumerate(gold_tags):
        ranking = np.argsort(-scores[i])
        ranked_tags = [corpus_tags[j] for j in ranking.tolist()]
        if ranked_tags[:1] == [gold]:
            recall1 += 1
        if gold in ranked_tags[:top_k]:
            recall3 += 1
        rr = 0.0
        for rank, tag in enumerate(ranked_tags, start=1):
            if tag == gold:
                rr = 1.0 / rank
                break
        mrr += rr
    n = len(gold_tags)
    return {
        "recall_at_1": recall1 / n,
        "recall_at_3": recall3 / n,
        "mrr": mrr / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--base-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--output", default="models/rag-embedder")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-examples", type=int, default=0, help="0 = use all")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    intents = load_intents(args.dataset or DEFAULT_DATASETS)
    train_intents, test_intents, _, _ = stratified_split(intents, test_size=args.test_size, seed=args.seed)

    train_examples = build_examples(train_intents)
    eval_queries = build_eval_queries(test_intents)
    corpus = build_corpus(train_intents)

    if args.max_train_examples and len(train_examples) > args.max_train_examples:
        rng = random.Random(args.seed)
        rng.shuffle(train_examples)
        train_examples = train_examples[: args.max_train_examples]

    if not train_examples:
        raise SystemExit("No training examples found.")
    if not eval_queries:
        raise SystemExit("No eval queries found.")

    model = SentenceTransformer(args.base_model)
    baseline = evaluate_retrieval(model, corpus, eval_queries, top_k=3)
    print("Baseline:", json.dumps(baseline, indent=2))

    loader = DataLoader(train_examples, shuffle=True, batch_size=args.batch_size)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    warmup_steps = max(10, int(len(loader) * args.epochs * 0.1))
    model.fit(
        train_objectives=[(loader, train_loss)],
        epochs=args.epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
    )

    tuned = evaluate_retrieval(model, corpus, eval_queries, top_k=3)
    print("Fine-tuned:", json.dumps(tuned, indent=2))

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save(str(output))

    result = RagTrainResult(
        base_model=args.base_model,
        output_dir=str(output),
        train_examples=len(train_examples),
        eval_queries=len(eval_queries),
        corpus_chunks=len(corpus),
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        baseline_recall_at_1=baseline["recall_at_1"],
        baseline_recall_at_3=baseline["recall_at_3"],
        baseline_mrr=baseline["mrr"],
        tuned_recall_at_1=tuned["recall_at_1"],
        tuned_recall_at_3=tuned["recall_at_3"],
        tuned_mrr=tuned["mrr"],
    )
    (output / "rag_training_metrics.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    print("\nTraining complete")
    print(json.dumps(asdict(result), indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        print(f"JSON report written to {args.json}")


if __name__ == "__main__":
    main()
