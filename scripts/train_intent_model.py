"""Fine-tune a transformer intent classifier on the project's intent datasets.

This creates a local model artifact for the chatbot's ML intent backend.

Examples:
    python scripts/train_intent_model.py
    python scripts/train_intent_model.py --model-name distilbert-base-uncased --epochs 5
    python scripts/train_intent_model.py --output models/intent-distilbert --json reports/intent-train.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import DEFAULT_DATASETS, load_intents  # noqa: E402
from src.evaluation import stratified_split  # noqa: E402


@dataclass
class TrainResult:
    model_name: str
    output_dir: str
    train_examples: int
    eval_examples: int
    test_examples: int
    labels: int
    epochs: int
    batch_size: int
    learning_rate: float
    seed: int
    eval_accuracy: float
    eval_macro_f1: float
    test_accuracy: float
    test_macro_f1: float


class IntentDataset(Dataset):
    def __init__(self, rows: list[tuple[str, str]], label2id: dict[str, int], tokenizer, max_length: int):
        self.rows = rows
        self.label2id = label2id
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        text, label = self.rows[index]
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
        )
        encoded["labels"] = self.label2id[label]
        return encoded


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rows_from_intents(intents: list[dict]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for intent in intents:
        tag = intent["tag"]
        if tag == "fallback":
            continue
        for pattern in intent.get("patterns", []):
            text = str(pattern).strip()
            if text:
                rows.append((text, tag))
    return rows


def evaluate_rows(model, loader, device) -> dict[str, float]:
    model.eval()
    preds: list[int] = []
    gold: list[int] = []
    loss_total = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss_total += float(out.loss.detach().cpu())
            preds.extend(out.logits.argmax(dim=-1).detach().cpu().tolist())
            gold.extend(batch["labels"].detach().cpu().tolist())
    return {
        "loss": loss_total / max(1, len(loader)),
        "accuracy": accuracy_score(gold, preds) if gold else 0.0,
        "macro_f1": f1_score(gold, preds, average="macro", zero_division=0) if gold else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", default=None)
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--output", default="models/intent-distilbert")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--eval-size", type=float, default=0.1, help="Fraction of train split used for eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    intents = load_intents(args.dataset or DEFAULT_DATASETS)
    train_intents, test_intents, ambiguous, _ = stratified_split(
        intents, test_size=args.test_size, seed=args.seed
    )
    train_rows_all = rows_from_intents(train_intents)
    test_rows = rows_from_intents(test_intents)

    # Small deterministic eval split from train rows (per-label where possible).
    by_label: dict[str, list[str]] = {}
    for text, label in train_rows_all:
        by_label.setdefault(label, []).append(text)
    train_rows: list[tuple[str, str]] = []
    eval_rows: list[tuple[str, str]] = []
    rng = random.Random(args.seed)
    for label, texts in sorted(by_label.items()):
        items = list(texts)
        rng.shuffle(items)
        n_eval = max(1, int(round(len(items) * args.eval_size))) if len(items) > 1 else 0
        if n_eval >= len(items):
            n_eval = 1 if len(items) > 1 else 0
        eval_rows.extend((t, label) for t in items[:n_eval])
        train_rows.extend((t, label) for t in items[n_eval:])
    if not eval_rows and train_rows:
        eval_rows = train_rows[: max(1, len(train_rows) // 10)]

    labels = sorted({label for _, label in train_rows_all})
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        IntentDataset(train_rows, label2id, tokenizer, args.max_length),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    eval_loader = DataLoader(
        IntentDataset(eval_rows, label2id, tokenizer, args.max_length),
        batch_size=args.batch_size,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        IntentDataset(test_rows, label2id, tokenizer, args.max_length),
        batch_size=args.batch_size,
        collate_fn=collator,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(0, total_steps // 10),
        num_training_steps=total_steps,
    )

    best_f1 = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += float(loss.detach().cpu())
        metrics = evaluate_rows(model, eval_loader, device)
        avg_loss = running / max(1, len(train_loader))
        print(
            f"epoch {epoch}/{args.epochs} train_loss={avg_loss:.4f} "
            f"eval_loss={metrics['loss']:.4f} eval_acc={metrics['accuracy']:.4f} eval_f1={metrics['macro_f1']:.4f}"
        )
        if metrics["macro_f1"] >= best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    eval_metrics = evaluate_rows(model, eval_loader, device)
    test_metrics = evaluate_rows(model, test_loader, device)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)

    result = TrainResult(
        model_name=args.model_name,
        output_dir=str(output),
        train_examples=len(train_rows),
        eval_examples=len(eval_rows),
        test_examples=len(test_rows),
        labels=len(labels),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        eval_accuracy=eval_metrics["accuracy"],
        eval_macro_f1=eval_metrics["macro_f1"],
        test_accuracy=test_metrics["accuracy"],
        test_macro_f1=test_metrics["macro_f1"],
    )
    (output / "training_metrics.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    meta = {
        "model_name": args.model_name,
        "labels": labels,
        "label2id": label2id,
        "id2label": id2label,
        "test_size": args.test_size,
        "eval_size": args.eval_size,
        "seed": args.seed,
        "ambiguous_train_only_patterns": ambiguous,
    }
    (output / "intent_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nTraining complete")
    print(json.dumps(asdict(result), indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
        print(f"JSON report written to {args.json}")


if __name__ == "__main__":
    main()
