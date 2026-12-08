"""Reindex a signed-in user's uploaded knowledge documents with current chunking.

Uses the same extractor/indexer as `/knowledge/upload`, so chunks and embeddings
match what the API serves after a chunking change. Requires the Supabase env
vars already used by the API (`.env`); no secrets are printed.

Examples:
    python scripts/reindex_knowledge.py --user-id <uuid> --dry-run
    python scripts/reindex_knowledge.py --user-id <uuid>
    python scripts/reindex_knowledge.py --user-id <uuid> --doc-id <doc-uuid>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import api  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", required=True, help="Supabase auth user id (uuid)")
    parser.add_argument("--doc-id", help="Only reindex this knowledge_documents id")
    parser.add_argument("--dry-run", action="store_true", help="Report documents without writing chunks")
    parser.add_argument(
        "--local-dir",
        default=str(ROOT / "data"),
        help="Fallback directory for documents missing from Storage (default: data/)",
    )
    args = parser.parse_args()

    store = api.store
    if not store.enabled:
        print("Supabase store is not configured; check SUPABASE_URL/SUPABASE_DB_URL.", file=sys.stderr)
        return 2

    docs = store.list_knowledge_documents(user_id=args.user_id)
    if args.doc_id:
        docs = [d for d in docs if str(d.get("id")) == args.doc_id]
    if not docs:
        print("No knowledge documents found for that user/filter.", file=sys.stderr)
        return 1

    failures = 0
    for doc in docs:
        title = str(doc.get("title") or doc.get("storage_path"))
        content = store.download_knowledge_file(storage_path=str(doc["storage_path"]))
        if content is None:
            # Older uploads may have recorded metadata while Storage was unavailable.
            fallback = Path(args.local_dir) / title
            if fallback.is_file():
                content = fallback.read_bytes()
                stored = store.upload_knowledge_file(user_id=args.user_id, filename=title, content=content)
                if stored:
                    store.set_document_storage_path(
                        user_id=args.user_id,
                        doc_id=str(doc.get("id")),
                        storage_path=stored,
                    )
                    print(f"[restore] {title}: uploaded to Storage at {stored}")
                else:
                    print(f"[warn] {title}: Storage upload failed ({store.last_error}); reindexing from {fallback}")
        if content is None:
            print(f"[fail] {title}: {store.last_error or 'download failed'}")
            failures += 1
            continue
        try:
            text = api._extract_document_text(title, content)
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"[fail] {title}: {type(e).__name__}: {e}")
            failures += 1
            continue
        if args.dry_run:
            print(f"[dry-run] {title}: {len(text)} chars")
            continue
        try:
            chunks, indexed = api._index_document_text(
                user_id=args.user_id,
                name=title,
                text=text,
                doc_id=str(doc.get("id") or "") or None,
            )
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"[fail] {title}: {type(e).__name__}: {e}")
            failures += 1
            continue
        print(f"[ok] {title}: chunks={chunks} indexed={indexed}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
