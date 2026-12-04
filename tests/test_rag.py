import unittest
from unittest.mock import patch

import numpy as np

from src.rag import RagChunk, RagIndex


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
