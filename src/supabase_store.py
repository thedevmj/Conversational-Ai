"""Optional Supabase/Postgres persistence for conversations and pgvector RAG.

This module is intentionally defensive: if Supabase env vars are missing or
dependencies unavailable, callers can fall back to in-memory/local behavior.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Iterable

from .rag import RagChunk, RagHit


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


@dataclass
class SupabaseConfig:
    db_url: str
    url: str
    service_role_key: str
    bucket: str = "knowledge"

    @classmethod
    def from_env(cls) -> "SupabaseConfig":
        db_url = _env("SUPABASE_DB_URL") or _env("DATABASE_URL")
        return cls(
            db_url=db_url,
            url=_env("SUPABASE_URL"),
            # Supabase dashboard now labels this "Secret key"; older name was service_role.
            service_role_key=_env("SUPABASE_SERVICE_ROLE_KEY") or _env("SUPABASE_SECRET_KEY"),
            bucket=_env("SUPABASE_STORAGE_BUCKET", "knowledge"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.db_url)


class SupabaseStore:
    def __init__(self, config: SupabaseConfig | None = None) -> None:
        self.config = config or SupabaseConfig.from_env()
        self.last_error: str | None = None
        self._conn: Any = None
        self._supabase: Any = None

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "db": bool(self.config.db_url),
            "storage": bool(self.config.url and self.config.service_role_key),
            "bucket": self.config.bucket,
            "last_error": self.last_error,
        }

    def _connect(self):
        if self._conn is not None:
            return self._conn
        if not self.enabled:
            return None
        try:
            import psycopg
            from pgvector.psycopg import register_vector

            self._conn = psycopg.connect(self.config.db_url, autocommit=True)
            register_vector(self._conn)
            self.last_error = None
            return self._conn
        except Exception as e:
            self.last_error = f"db_connect: {type(e).__name__}: {str(e)[:160]}"
            self._conn = None
            return None

    def _client(self):
        if self._supabase is not None:
            return self._supabase
        if not (self.config.url and self.config.service_role_key):
            return None
        try:
            from supabase import create_client

            self._supabase = create_client(self.config.url, self.config.service_role_key)
            return self._supabase
        except Exception as e:
            self.last_error = f"supabase_client: {type(e).__name__}: {str(e)[:160]}"
            return None

    # ----------------------------- Auth -----------------------------
    def get_user(self, access_token: str | None) -> dict[str, Any] | None:
        token = (access_token or "").strip()
        if not token:
            return None
        client = self._client()
        if client is None:
            return None
        try:
            res = client.auth.get_user(token)
            user = getattr(res, "user", None)
            if not user:
                return None
            return {
                "id": str(getattr(user, "id", "")),
                "email": getattr(user, "email", None),
            }
        except Exception as e:
            self.last_error = f"auth: {type(e).__name__}: {str(e)[:160]}"
            return None

    # ------------------------- Conversations ------------------------
    def ensure_conversation(self, *, conversation_id: str, user_id: str, title: str | None = None) -> None:
        conn = self._connect()
        if conn is None:
            return
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    insert into public.conversations (id, user_id, title)
                    values (%s::uuid, %s::uuid, %s)
                    on conflict (id) do update set updated_at = now()
                    """,
                    (conversation_id, user_id, title),
                )
        except Exception as e:
            self.last_error = f"ensure_conversation: {type(e).__name__}: {str(e)[:160]}"

    def add_message(self, *, conversation_id: str, user_id: str, role: str, content: str, meta: dict[str, Any] | None = None) -> None:
        conn = self._connect()
        if conn is None:
            return
        meta = meta or {}
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    insert into public.messages (
                      conversation_id, user_id, role, content, intent, confidence, matched, source, match_reason, verified_note, rag_hits
                    ) values (%s::uuid,%s::uuid,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)
                    """,
                    (
                        conversation_id,
                        user_id,
                        role,
                        content,
                        meta.get("intent"),
                        meta.get("confidence"),
                        meta.get("matched"),
                        meta.get("source"),
                        meta.get("match_reason"),
                        meta.get("verified_note"),
                        json.dumps(meta.get("rag_hits", [])),
                    ),
                )
                cur.execute("update public.conversations set updated_at=now() where id=%s::uuid", (conversation_id,))
        except Exception as e:
            self.last_error = f"add_message: {type(e).__name__}: {str(e)[:160]}"

    def history(self, *, conversation_id: str, user_id: str, limit: int = 10) -> list[dict[str, str]]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select role, content from public.messages
                    where conversation_id=%s::uuid and user_id=%s::uuid
                    order by created_at desc
                    limit %s
                    """,
                    (conversation_id, user_id, limit),
                )
                rows = cur.fetchall() or []
            rows.reverse()
            return [{"role": r, "content": c} for r, c in rows]
        except Exception as e:
            self.last_error = f"history: {type(e).__name__}: {str(e)[:160]}"
            return []

    def clear_conversation(self, *, conversation_id: str, user_id: str) -> bool:
        conn = self._connect()
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "delete from public.conversations where id=%s::uuid and user_id=%s::uuid",
                    (conversation_id, user_id),
                )
                return cur.rowcount > 0
        except Exception as e:
            self.last_error = f"clear_conversation: {type(e).__name__}: {str(e)[:160]}"
            return False

    # ----------------------------- RAG ------------------------------
    def _ensure_storage_bucket(self, client) -> None:
        """Create the configured Storage bucket if it does not exist yet."""
        try:
            buckets = client.storage.list_buckets() or []
            names = {
                (b.get("name") if isinstance(b, dict) else getattr(b, "name", None))
                for b in buckets
            }
            if self.config.bucket in names:
                return
            client.storage.create_bucket(self.config.bucket)
            self.last_error = None
        except Exception as e:
            self.last_error = f"ensure_bucket: {type(e).__name__}: {str(e)[:160]}"

    def upload_knowledge_file(self, *, user_id: str, filename: str, content: bytes, content_type: str = "text/plain") -> str | None:
        client = self._client()
        if client is None:
            return None
        self._ensure_storage_bucket(client)
        safe = "".join(ch if ch.isalnum() or ch in {".", "-", "_"} else "-" for ch in filename).strip("-") or "document.txt"
        path = f"{user_id}/{safe}"
        try:
            client.storage.from_(self.config.bucket).upload(
                path,
                content,
                {"content-type": content_type, "upsert": "true"},
            )
            return path
        except Exception as e:
            self.last_error = f"upload_knowledge_file: {type(e).__name__}: {str(e)[:160]}"
            return None

    def record_knowledge_document(self, *, user_id: str, storage_path: str, title: str, mime_type: str, size_bytes: int) -> str | None:
        conn = self._connect()
        if conn is None:
            return None
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    insert into public.knowledge_documents (user_id, storage_path, title, mime_type, size_bytes)
                    values (%s::uuid,%s,%s,%s,%s)
                    on conflict (user_id, storage_path) do update
                    set title=excluded.title, mime_type=excluded.mime_type, size_bytes=excluded.size_bytes
                    returning id::text
                    """,
                    (user_id, storage_path, title, mime_type, size_bytes),
                )
                row = cur.fetchone()
                return row[0] if row else None
        except Exception as e:
            self.last_error = f"record_knowledge_document: {type(e).__name__}: {str(e)[:160]}"
            return None

    def delete_user_doc_chunks(self, *, user_id: str, source: str) -> None:
        conn = self._connect()
        if conn is None:
            return
        try:
            with conn.cursor() as cur:
                cur.execute("delete from public.rag_chunks where user_id=%s::uuid and source=%s and kind='doc'", (user_id, source))
        except Exception as e:
            self.last_error = f"delete_user_doc_chunks: {type(e).__name__}: {str(e)[:160]}"

    def list_knowledge_documents(self, *, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select k.id::text, k.title, k.storage_path, k.mime_type, k.size_bytes, k.created_at,
                           (select count(*) from public.rag_chunks c where c.doc_id = k.id) as chunk_count
                    from public.knowledge_documents k
                    where k.user_id=%s::uuid
                    order by k.created_at desc
                    limit %s
                    """,
                    (user_id, limit),
                )
                rows = cur.fetchall() or []
            return [
                {
                    "id": r[0],
                    "title": r[1] or r[2].rsplit("/", 1)[-1],
                    "storage_path": r[2],
                    "mime_type": r[3],
                    "size_bytes": int(r[4] or 0),
                    "created_at": r[5].isoformat() if r[5] else None,
                    "chunk_count": int(r[6] or 0),
                }
                for r in rows
            ]
        except Exception as e:
            self.last_error = f"list_knowledge_documents: {type(e).__name__}: {str(e)[:160]}"
            return []

    def download_knowledge_file(self, *, storage_path: str) -> bytes | None:
        client = self._client()
        if client is None:
            return None
        try:
            return client.storage.from_(self.config.bucket).download(storage_path)
        except Exception as e:
            self.last_error = f"download_knowledge_file: {type(e).__name__}: {str(e)[:160]}"
            return None

    def set_document_storage_path(self, *, user_id: str, doc_id: str, storage_path: str) -> bool:
        conn = self._connect()
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "update public.knowledge_documents set storage_path=%s where id=%s::uuid and user_id=%s::uuid",
                    (storage_path, doc_id, user_id),
                )
                return cur.rowcount > 0
        except Exception as e:
            self.last_error = f"set_document_storage_path: {type(e).__name__}: {str(e)[:160]}"
            return False

    def delete_knowledge_document(self, *, user_id: str, doc_id: str) -> bool:
        conn = self._connect()
        if conn is None:
            return False
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "select storage_path from public.knowledge_documents where id=%s::uuid and user_id=%s::uuid",
                    (doc_id, user_id),
                )
                row = cur.fetchone()
                if not row:
                    return False
                storage_path = str(row[0])
                # rag_chunks cascade on doc delete.
                cur.execute(
                    "delete from public.knowledge_documents where id=%s::uuid and user_id=%s::uuid",
                    (doc_id, user_id),
                )
        except Exception as e:
            self.last_error = f"delete_knowledge_document: {type(e).__name__}: {str(e)[:160]}"
            return False
        client = self._client()
        if client is not None:
            try:
                client.storage.from_(self.config.bucket).remove([storage_path])
            except Exception as e:
                self.last_error = f"delete_knowledge_storage: {type(e).__name__}: {str(e)[:160]}"
        return True

    def list_conversations(self, *, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select c.id::text, coalesce(c.title, ''), c.updated_at,
                           (select m.content from public.messages m where m.conversation_id=c.id and m.role='user' order by m.created_at asc limit 1) as first_user
                    from public.conversations c
                    where c.user_id=%s::uuid
                    order by c.updated_at desc
                    limit %s
                    """,
                    (user_id, limit),
                )
                rows = cur.fetchall() or []
            return [{"id": r[0], "title": r[1] or (r[3] or "New conversation"), "updated_at": r[2].isoformat() if r[2] else None} for r in rows]
        except Exception as e:
            self.last_error = f"list_conversations: {type(e).__name__}: {str(e)[:160]}"
            return []

    def get_messages(self, *, conversation_id: str, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    select id::text, role, content, intent, confidence, matched, source, match_reason, verified_note, rag_hits
                    from public.messages
                    where conversation_id=%s::uuid and user_id=%s::uuid
                    order by created_at asc
                    limit %s
                    """,
                    (conversation_id, user_id, limit),
                )
                rows = cur.fetchall() or []
            out = []
            for r in rows:
                out.append({"id": r[0], "role": r[1], "content": r[2], "intent": r[3], "confidence": r[4], "matched": r[5], "source": r[6], "match_reason": r[7], "verified_note": r[8], "rag_hits": r[9] or []})
            return out
        except Exception as e:
            self.last_error = f"get_messages: {type(e).__name__}: {str(e)[:160]}"
            return []

    def upsert_rag_chunks(self, chunks: Iterable[RagChunk], embeddings: list[list[float]], *, user_id: str | None = None, doc_id: str | None = None) -> int:
        conn = self._connect()
        if conn is None:
            return 0
        rows = []
        for chunk, emb in zip(chunks, embeddings):
            rows.append((user_id, doc_id, chunk.chunk_id, chunk.source, chunk.kind, chunk.tag, chunk.text, emb, json.dumps({})))
        if not rows:
            return 0
        try:
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    insert into public.rag_chunks (user_id, doc_id, chunk_id, source, kind, tag, content, embedding, metadata)
                    values (%s::uuid,%s::uuid,%s,%s,%s,%s,%s,%s,%s::jsonb)
                    on conflict (chunk_id, coalesce(user_id, '00000000-0000-0000-0000-000000000000'::uuid))
                    do update set source=excluded.source, kind=excluded.kind, tag=excluded.tag, content=excluded.content, embedding=excluded.embedding, metadata=excluded.metadata
                    """,
                    rows,
                )
            return len(rows)
        except Exception as e:
            self.last_error = f"upsert_rag_chunks: {type(e).__name__}: {str(e)[:160]}"
            return 0

    def search_rag(self, query_embedding: list[float], *, user_id: str | None = None, top_k: int = 3, min_score: float = 0.25) -> list[RagHit]:
        conn = self._connect()
        if conn is None:
            return []
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "select chunk_id, source, kind, tag, content, score from public.match_rag_chunks(%s::vector, %s, %s, %s::uuid)",
                    (query_embedding, top_k, min_score, user_id),
                )
                rows = cur.fetchall() or []
            hits: list[RagHit] = []
            for chunk_id, source, kind, tag, content, score in rows:
                hits.append(RagHit(chunk=RagChunk(chunk_id=chunk_id, source=source, text=content, kind=kind, tag=tag), score=float(score)))
            return hits
        except Exception as e:
            self.last_error = f"search_rag: {type(e).__name__}: {str(e)[:160]}"
            return []
