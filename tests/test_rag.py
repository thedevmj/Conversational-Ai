import unittest
from unittest.mock import patch

import numpy as np

from src.rag import RagChunk, RagIndex, _chunk_text


class FakeModel:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        vectors = []
        for text in texts:
            key = text.lower()
            vec = None
            for k, v in self.mapping.items():
                if k in key:
                    vec = v
                    break
            if vec is None:
                vec = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(vec) or 1.0
                vec = vec / norm
            vectors.append(np.asarray(vec, dtype=np.float32))
        arr = np.stack(vectors)
        return arr


class RagIndexTests(unittest.TestCase):
    def test_from_env_does_not_index_codebase_by_default(self):
        import os
        old_flag = os.environ.pop("RAG_INDEX_CODEBASE", None)
        old_dir = os.environ.pop("RAG_CODEBASE_DIR", None)
        try:
            rag = RagIndex.from_env()
            self.assertIsNone(rag.codebase_dir)
        finally:
            if old_flag is not None:
                os.environ["RAG_INDEX_CODEBASE"] = old_flag
            if old_dir is not None:
                os.environ["RAG_CODEBASE_DIR"] = old_dir

    def test_build_and_search_intent_chunks(self):
        idx = RagIndex(enabled=True, model_name="fake", top_k=2, min_score=0.1)
        idx._model = FakeModel(
            {
                "biolum": np.array([1.0, 0.0, 0.0], dtype=np.float32),
                "glow": np.array([0.95, 0.05, 0.0], dtype=np.float32),
                "refund": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            }
        )
        intents = [
            {
                "tag": "topic_bioluminescence",
                "patterns": ["why do animals glow", "bioluminescence"],
                "responses": ["Some sea creatures glow due to bioluminescence."],
            },
            {"tag": "refund", "patterns": ["refund"], "responses": ["Refund policy..."]},
        ]
        idx.build(intents)
        hits = idx.search("why do creatures glow?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.tag, "topic_bioluminescence")

    def test_chunking_starts_at_sentence_boundaries_and_overlaps(self):
        text = (
            "SELECT statement basics. It retrieves rows from a table. "
            "Use a WHERE clause to filter rows. Joins combine related tables.\n\n"
            "GROUP BY aggregates rows. HAVING filters groups. ORDER BY sorts results."
        )
        chunks = _chunk_text(text, max_chars=110, overlap_chars=30)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 130)
            self.assertFalse(chunk.startswith("from a table"))
        joined = " ".join(chunks)
        self.assertIn("SELECT statement basics", joined)
        self.assertIn("ORDER BY sorts results", joined)

    def test_lexical_overlap_ranks_doc_chunk_above_semantic_only_chunk(self):
        idx = RagIndex(enabled=True, model_name="fake", top_k=2, min_score=0.1)
        idx._model = FakeModel(
            {
                "glow": np.array([0.8, 0.2, 0.0], dtype=np.float32),
                "sql": np.array([0.72, 0.28, 0.0], dtype=np.float32),
            }
        )
        idx._chunks = [
            RagChunk("intent:glow:0", "intent:glow", "Topic: glow Answer: glow", "intent", "glow"),
            RagChunk("doc:manual:0", "SQL-Manual-Full.txt", "SQL INNER JOIN example", "doc"),
        ]
        idx._embeddings = np.stack(
            [
                np.array([0.9, 0.1, 0.0], dtype=np.float32),
                np.array([0.88, 0.12, 0.0], dtype=np.float32),
            ]
        )
        hits = idx.search("how does SQL JOIN work?")
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk.source, "SQL-Manual-Full.txt")

    def test_rerank_hits_prefers_lexical_overlap_and_dedupes(self):
        from src.rag import RagHit

        generic = RagHit(
            chunk=RagChunk("doc:manual:0", "SQL-Manual-Full.txt", "This section covers comparisons.", "doc"),
            score=0.51,
        )
        exact = RagHit(
            chunk=RagChunk("doc:manual:1", "SQL-Manual-Full.txt", "Use INNER JOIN to combine rows.", "doc"),
            score=0.50,
        )
        duplicate = RagHit(
            chunk=RagChunk("doc:manual:2", "SQL-Manual-Full.txt", "Use INNER JOIN to combine rows.", "doc"),
            score=0.49,
        )
        out = RagIndex.rerank_hits("how do I use inner join?", [generic, exact, duplicate], top_k=3)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].chunk.chunk_id, "doc:manual:1")
        self.assertGreater(out[0].score, out[1].score)

    def test_format_hits(self):
        hit_chunk = RagChunk(
            chunk_id="intent:x:0",
            source="intent:x",
            text="Topic: x\nAnswer: hello world",
            kind="intent",
            tag="x",
        )
        from src.rag import RagHit

        text = RagIndex.format_hits([RagHit(chunk=hit_chunk, score=0.9)])
        self.assertIn("hello world", text)
        self.assertIn("intent:x", text)


if __name__ == "__main__":
    unittest.main()
