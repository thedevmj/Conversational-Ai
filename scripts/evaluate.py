"""Evaluate intent-matching accuracy on a held-out split of the datasets.

Run from the project root:
    python scripts/evaluate.py
    python scripts/evaluate.py --json reports/evaluation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.datasets import DEFAULT_DATASETS, load_intents  # noqa: E402
from src.evaluation import evaluate  # noqa: E402


def print_report(report) -> None:
    print("Intent-matching evaluation")
    print("=" * 64)
    print(
        f"Train patterns: {report.train_patterns} | "
        f"Test patterns: {report.test_patterns} | "
        f"Ambiguous patterns (train only): {report.ambiguous_patterns}"
    )
    print(
        f"Accuracy: {report.accuracy:.1%} "
        f"({report.correct}/{report.total} correct)"
    )
    print(
        f"Accepted: {report.accepted}/{report.total} | "
        f"Accepted precision: {report.accepted_precision:.1%}"
    )

    if report.slices:
        print("\nSlices:")
        for slice_metrics in report.slices:
            print(
                f"  {slice_metrics.name:<14} "
                f"acc={slice_metrics.accuracy:.1%} "
                f"({slice_metrics.correct}/{slice_metrics.total}) "
                f"fallback={slice_metrics.fallback_rate:.1%} "
                f"wrong_confident={slice_metrics.wrong_but_confident}"
            )

    if report.fallback_reasons:
        print("\nFallback reasons:")
        for reason, count in report.fallback_reasons:
            print(f"  {reason:<20} {count:>4}")

    print("\nPer-intent results (sorted by F1):")
    print(f"{'TAG':<32}{'SUP':>5}{'PREC':>8}{'RECALL':>8}{'F1':>8}")
    print("-" * 64)
    for metrics in sorted(
        report.per_intent, key=lambda item: (-item.f1, item.tag)
    ):
        print(
            f"{metrics.tag:<32}{metrics.support:>5}"
            f"{metrics.precision:>8.2f}{metrics.recall:>8.2f}{metrics.f1:>8.2f}"
        )

    if report.confusions:
        print("\nMost common confusions (true -> predicted):")
        for gold, guess, count in report.confusions[:10]:
            print(f"  {gold:<28} -> {guess:<28} {count:>3}")

    if report.errors:
        print("\nSample mistakes:")
        for gold, guess, pattern in report.errors[:8]:
            print(f"  {pattern!r}\n    expected {gold}, got {guess}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--imported-threshold", type=float, default=0.35)
    parser.add_argument("--min-token-overlap", type=float, default=0.34)
    parser.add_argument("--allow-unknown-content", action="store_true")
    parser.add_argument("--unknown-coverage-floor", type=float, default=0.5)
    parser.add_argument("--no-synonym-expansion", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", default=None, help="Fine-tuned intent model dir (optional)")
    parser.add_argument("--model-threshold", type=float, default=0.45)
    parser.add_argument(
        "--dataset", action="append", default=None,
        help="JSON/CSV file or folder; repeatable. Defaults to all bundled datasets.",
    )
    parser.add_argument("--json", type=Path, default=None, help="Write a JSON report")
    args = parser.parse_args()

    intents = load_intents(args.dataset or DEFAULT_DATASETS)
    report = evaluate(
        intents,
        threshold=args.threshold,
        imported_threshold=args.imported_threshold,
        min_token_overlap=args.min_token_overlap,
        reject_unknown_content=not args.allow_unknown_content,
        unknown_coverage_floor=args.unknown_coverage_floor,
        expand_synonyms=not args.no_synonym_expansion,
        test_size=args.test_size,
        seed=args.seed,
        model_path=args.model_path,
        model_threshold=args.model_threshold,
    )
    print_report(report)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nJSON report written to {args.json}")


if __name__ == "__main__":
    main()
