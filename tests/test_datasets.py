import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.chatbot import ChatBot
from src.datasets import DEFAULT_DATASETS, load_intents


class DatasetTests(unittest.TestCase):
    def test_load_and_merge_json_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            json_file = folder / "extra.json"
            json_file.write_text(
                json.dumps(
                    {
                        "intents": [
                            {
                                "tag": "pets",
                                "patterns": ["do you like cats"],
                                "responses": ["Yes, I like cats!"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            csv_file = folder / "more.csv"
            with csv_file.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["tag", "pattern", "response"])
                writer.writerow(["pets", "do you like cats", "Yes, I like cats!"])
                writer.writerow(["pets", "tell me about dogs", "Dogs are great!"])

            intents = load_intents(folder)
            pets = next(intent for intent in intents if intent["tag"] == "pets")
            self.assertEqual(
                pets["patterns"], ["do you like cats", "tell me about dogs"]
            )
            self.assertEqual(
                pets["responses"], ["Yes, I like cats!", "Dogs are great!"]
            )

    def test_csv_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aliases.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["intent", "text", "answer"])
                writer.writerow(["weather", "is it sunny", "I can't check weather."])

            intents = load_intents(path)
            self.assertEqual(intents[0]["tag"], "weather")
            self.assertEqual(intents[0]["patterns"], ["is it sunny"])

    def test_default_datasets_include_kaggle_intents(self):
        bot = ChatBot(intents_path=DEFAULT_DATASETS, randomize_responses=False)
        self.assertIn("email_request", bot.tags)
        self.assertIn("shop_refund", bot.tags)
        self.assertGreater(bot.pattern_count, 2000)
        # Demo-only files are opt-in: marine topic and query-router samples.
        self.assertNotIn("route_image", bot.tags)
        self.assertNotIn("topic_bioluminescence", bot.tags)

    def test_topic_template_is_loadable(self):
        template = (
            Path(__file__).resolve().parent.parent / "data" / "topic_intents.csv"
        )
        intents = load_intents(template)
        self.assertTrue(intents)
        self.assertTrue(
            all(intent["patterns"] and intent["responses"] for intent in intents)
        )

    def test_topic_csv_rows_are_treated_as_curated(self):
        template = (
            Path(__file__).resolve().parent.parent / "data" / "topic_intents.csv"
        )
        intents = load_intents(template)
        tags = {intent["tag"] for intent in intents}
        self.assertIn("topic_coral_reef", tags)
        self.assertIn("learning_overview", tags)
        self.assertTrue(all(intent["priority"] == 1 for intent in intents))


if __name__ == "__main__":
    unittest.main()
