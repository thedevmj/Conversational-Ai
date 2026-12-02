import unittest

from src.conversation import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def test_history_tracks_exchanges_and_can_be_cleared(self):
        store = ConversationStore()
        store.add_exchange("abc", "hello", "Hi there!")
        store.add_exchange("abc", "how are you?", "Doing well, thanks!")

        history = store.history("abc")
        self.assertEqual(
            [(turn["role"], turn["content"]) for turn in history],
            [
                ("user", "hello"),
                ("assistant", "Hi there!"),
                ("user", "how are you?"),
                ("assistant", "Doing well, thanks!"),
            ],
        )

        self.assertTrue(store.clear("abc"))
        self.assertEqual(store.history("abc"), [])
        self.assertFalse(store.clear("abc"))

    def test_history_is_bounded(self):
        store = ConversationStore(max_turns=4)
        for index in range(5):
            store.add_exchange("abc", f"q{index}", f"a{index}")

        history = store.history("abc")
        self.assertEqual(len(history), 4)
        self.assertEqual(history[-1], {"role": "assistant", "content": "a4"})

    def test_missing_id_has_no_history(self):
        self.assertEqual(ConversationStore().history(None), [])


if __name__ == "__main__":
    unittest.main()
