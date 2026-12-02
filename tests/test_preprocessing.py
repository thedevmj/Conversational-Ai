import unittest

from src.preprocessing import normalize, tokenize


class PreprocessingTests(unittest.TestCase):
    def test_tokenize_lowercases_and_drops_punctuation(self):
        tokens = tokenize("Hello, there! How's it going?")
        self.assertIn("hello", tokens)
        self.assertIn("there", tokens)
        self.assertTrue(all("'" not in token for token in tokens))

    def test_lemmatizes_plurals(self):
        self.assertIn("hour", normalize("what are your hours"))
        self.assertIn("country", normalize("which countries do you know"))

    def test_removes_stopwords(self):
        self.assertEqual(normalize("the quick brown fox"), "quick brown fox")

    def test_keeps_words_when_everything_is_a_stopword(self):
        self.assertTrue(normalize("how are you"))

    def test_normalize_is_idempotent(self):
        once = normalize("What is the price?")
        self.assertEqual(normalize(once), once)


if __name__ == "__main__":
    unittest.main()
