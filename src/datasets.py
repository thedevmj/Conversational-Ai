"""Load intents from one or more JSON/CSV datasets.

The default dataset is ``intents.json``. You can add more files (or a whole
folder) and they are merged by intent tag: patterns and responses from every
source are combined and de-duplicated. Each intent also gets a ``priority``:
1 for hand-written JSON or the curated ``topic_intents.csv`` knowledge base,
0 for imported CSV, so the matcher can prefer curated answers when scores are
equal.

Supported formats:

* JSON — ``{"intents": [{"tag", "patterns", "responses"}, ...]}`` or a bare list.
* CSV — one example per row with columns ``tag``, ``pattern``, ``response``.
  Column aliases: ``intent|label``, ``text|utterance|question``,
  ``answer|reply``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

Source = str | Path | Iterable[str | Path]

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The marine topic template and the query-router demo are not part of the
# general-knowledge assistant by default. They can still be loaded explicitly by
# passing the file path.
DEFAULT_SKIPPED_FILES: frozenset[str] = frozenset(
    {"topic_intents.csv", "kaggle_query_intents.csv"}
)

# Hand-written intents plus every general JSON/CSV file in data/.
DEFAULT_DATASETS: list[Path] = [
    PROJECT_ROOT / "intents.json",
    *sorted(
        child
        for child in (PROJECT_ROOT / "data").iterdir()
        if child.suffix.lower() in {".json", ".csv"}
        and child.name not in DEFAULT_SKIPPED_FILES
    ),
]

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "tag": ("tag", "intent", "label"),
    "pattern": ("pattern", "text", "utterance", "question"),
    "response": ("response", "answer", "reply"),
}


def expand_sources(source: Source) -> list[Path]:
    """Turn a path, folder or iterable of paths into a flat list of files."""
    if isinstance(source, (str, Path)):
        items: list[str | Path] = [source]
    else:
        items = list(source)

    files: list[Path] = []
    for item in items:
        path = Path(item)
        if path.is_dir():
            files.extend(
                sorted(
                    child
                    for child in path.iterdir()
                    if child.suffix.lower() in {".json", ".csv"}
                )
            )
        else:
            files.append(path)
    return files


def _column(fieldnames: list[str], key: str) -> str | None:
    lowered = {name.strip().lower(): name for name in fieldnames if name}
    for alias in _COLUMN_ALIASES[key]:
        if alias in lowered:
            return lowered[alias]
    return None


def _read_json(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("intents")
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of intents")
    return data


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or []
        tag_col = _column(fieldnames, "tag")
        pattern_col = _column(fieldnames, "pattern")
        response_col = _column(fieldnames, "response")

        if not tag_col or not pattern_col or not response_col:
            raise ValueError(
                f"{path}: CSV needs tag/pattern/response columns "
                "(aliases: intent/label, text/utterance, answer/reply)"
            )

        grouped: dict[str, dict[str, Any]] = {}
        for row in reader:
            tag = (row.get(tag_col) or "").strip()
            pattern = (row.get(pattern_col) or "").strip()
            response = (row.get(response_col) or "").strip()
            if not tag or not pattern:
                continue
            intent = grouped.setdefault(
                tag, {"tag": tag, "patterns": [], "responses": []}
            )
            intent["patterns"].append(pattern)
            if response and response not in intent["responses"]:
                intent["responses"].append(response)

    if not grouped:
        raise ValueError(f"{path}: no valid CSV rows found")
    return list(grouped.values())


def _validate(intent: dict[str, Any], source: Path, priority: int) -> dict[str, Any]:
    for key in ("tag", "patterns", "responses"):
        if key not in intent:
            raise ValueError(f"{source}: intent is missing '{key}': {intent}")
    tag = str(intent["tag"]).strip()
    if not tag:
        raise ValueError(f"{source}: intent tag cannot be empty")

    patterns = [str(item).strip() for item in intent["patterns"] if str(item).strip()]
    responses = [str(item).strip() for item in intent["responses"] if str(item).strip()]
    if not responses or (not patterns and tag != "fallback"):
        raise ValueError(f"{source}: intent '{tag}' needs patterns and responses")
    return {
        "tag": tag,
        "patterns": patterns,
        "responses": responses,
        # JSON files are hand-maintained; CSVs are imported datasets.
        "priority": priority,
    }


def load_intents(source: Source) -> list[dict[str, Any]]:
    """Load and merge all intents from ``source`` (file, folder or list)."""
    paths = expand_sources(source)
    if not paths:
        raise ValueError("No dataset files given")

    merged: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        if path.suffix.lower() == ".json":
            raw = _read_json(path)
        elif path.suffix.lower() == ".csv":
            try:
                raw = _read_csv(path)
            except ValueError as error:
                # Allow non-intent CSVs to live in data/ without breaking the bot.
                if "CSV needs tag/pattern/response columns" in str(error):
                    print(f"[datasets] Skipping incompatible CSV: {path.name}")
                    continue
                raise
        else:
            raise ValueError(f"Unsupported dataset format: {path}")

        # The topic knowledge base is curated even though it is stored as CSV.
        curated_csv = path.name == "topic_intents.csv"
        priority = 1 if path.suffix.lower() == ".json" or curated_csv else 0
        for item in raw:
            intent = _validate(item, path, priority)
            entry = merged.setdefault(
                intent["tag"],
                {
                    "tag": intent["tag"],
                    "patterns": [],
                    "responses": [],
                    "priority": 0,
                },
            )
            entry["priority"] = max(entry["priority"], intent["priority"])
            for pattern in intent["patterns"]:
                if pattern not in entry["patterns"]:
                    entry["patterns"].append(pattern)
            for response in intent["responses"]:
                if response not in entry["responses"]:
                    entry["responses"].append(response)

    # Topic-mode knowledge bases are curated content even when stored as CSV.
    # They get the same threshold, tie-break and match guard as hand-written
    # intents instead of being treated like noisy imported datasets.
    for entry in merged.values():
        if entry["tag"].startswith("topic_"):
            entry["priority"] = 1

    return list(merged.values())
