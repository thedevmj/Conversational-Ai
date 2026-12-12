import unittest
from pathlib import Path

from src.chatbot import ChatBot, DEFAULT_INTENTS
from src.datasets import DEFAULT_DATASETS, load_intents
from src.evaluation import stratified_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOPIC_DATASET = PROJECT_ROOT / "data" / "topic_intents.csv"
QUERY_ROUTER_DATASET = PROJECT_ROOT / "data" / "kaggle_query_intents.csv"
TOPIC_DATASETS = [*DEFAULT_DATASETS, TOPIC_DATASET]
LEGACY_DATASETS = [*TOPIC_DATASETS, QUERY_ROUTER_DATASET]


class ChatBotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = ChatBot(
            intents_path=DEFAULT_INTENTS,
            threshold=0.2,
            randomize_responses=False,
        )

    def test_loads_intents(self):
        self.assertGreater(self.bot.pattern_count, 50)
        self.assertIn("greeting", self.bot.tags)
        self.assertNotIn("fallback", self.bot.tags)

    def test_exact_pattern_matches_intent(self):
        match = self.bot.predict_intent("good morning")
        self.assertEqual(match.tag, "greeting")
        self.assertGreater(match.confidence, 0.9)

    def test_paraphrase_matches_intent(self):
        match = self.bot.predict_intent("when are you open?")
        self.assertEqual(match.tag, "hours")

    def test_unrelated_message_falls_back(self):
        match = self.bot.predict_intent("purple elephant quantum banana")
        self.assertEqual(match.tag, "fallback")
        self.assertFalse(match.matched)

    def test_empty_message_falls_back(self):
        self.assertEqual(self.bot.predict_intent("   ").tag, "fallback")

    def test_response_belongs_to_predicted_intent(self):
        match = self.bot.predict_intent("thank you so much")
        response = self.bot.respond("thank you so much")
        self.assertEqual(match.tag, "thanks")
        self.assertIn(response, match.responses)

    def test_response_is_randomized_by_default(self):
        bot = ChatBot(intents_path=DEFAULT_INTENTS, randomize_responses=True)
        responses = {bot.respond("hi") for _ in range(30)}
        self.assertTrue(responses.issubset(set(bot.responses_by_tag["greeting"])))

    def test_custom_threshold_forces_fallback(self):
        strict = ChatBot(
            intents_path=DEFAULT_INTENTS,
            threshold=1.01,
            imported_threshold=1.01,
            randomize_responses=False,
        )
        self.assertEqual(strict.predict_intent("hello there").tag, "fallback")

    def test_top_matches_are_sorted(self):
        matches = self.bot.top_matches("how much does it cost")
        self.assertTrue(matches)
        self.assertGreaterEqual(matches[0][1], matches[-1][1])


class PrioritizedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = ChatBot(
            intents_path=DEFAULT_DATASETS, randomize_responses=False
        )

    def test_features_question_is_not_stolen_by_imported_data(self):
        match = self.bot.predict_intent("what are your features")
        self.assertEqual(match.tag, "features")
        self.assertIn("uploaded documents", self.bot.response_for(match).lower())

    def test_negative_feedback_is_acknowledged(self):
        message = (
            "current consition and replies ,are too weak and it is not acting "
            "like a chatbot at all"
        )
        match = self.bot.predict_intent(message)
        self.assertEqual(match.tag, "bot_feedback")
        self.assertIn("upload", self.bot.response_for(match).lower())

    def test_weak_imported_match_falls_back(self):
        self.assertEqual(self.bot.predict_intent("look into it").tag, "fallback")

    def test_clear_imported_intent_still_matches(self):
        self.assertEqual(
            self.bot.predict_intent("please refund my order").tag, "shop_refund"
        )


class MatchQualityGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bot = ChatBot(
            intents_path=TOPIC_DATASETS,
            randomize_responses=False,
        )

    def test_synonym_paraphrase_routes_to_correct_topic(self):
        match = self.bot.predict_intent("why do some sea creatures shine")
        self.assertEqual(match.tag, "topic_bioluminescence")
        self.assertEqual(match.reason, "matched")

    def test_synonym_paraphrase_survives_extra_wording(self):
        match = self.bot.predict_intent("how are coral reefs constructed")
        self.assertEqual(match.tag, "topic_coral_reef")

    def test_low_overlap_generic_collapse_falls_back(self):
        match = self.bot.predict_intent("can creatures be bright at night")
        self.assertEqual(match.tag, "fallback")

    def test_unknown_coverage_floor_controls_veto(self):
        message = "why do some sea creatures shine brightly"
        loose = ChatBot(
            intents_path=TOPIC_DATASETS,
            randomize_responses=False,
            unknown_coverage_floor=0.5,
        )
        strict = ChatBot(
            intents_path=TOPIC_DATASETS,
            randomize_responses=False,
            unknown_coverage_floor=0.75,
        )
        self.assertEqual(loose.predict_intent(message).tag, "topic_bioluminescence")
        self.assertEqual(strict.predict_intent(message).tag, "fallback")

    def test_normal_topic_question_still_matches(self):
        match = self.bot.predict_intent("what is bioluminescence")
        self.assertEqual(match.tag, "topic_bioluminescence")

    def test_predefined_questions_have_reliable_exact_match(self):
        cases = {
            "What are your features?": "features",
            "What can you do?": "help",
            "How does this chatbot work?": "how_it_works",
            "What are your hours?": "hours",
            "Tell me a joke": "joke",
            "What is marine life?": "topic_overview",
            "How do coral reefs work?": "topic_coral_reef",
            "Why do some sea creatures glow?": "topic_bioluminescence",
            "How do whales use echolocation?": "topic_echolocation",
            "What threatens marine life?": "topic_threats",
            "How can we protect the ocean?": "topic_conservation",
        }
        for question, expected_tag in cases.items():
            with self.subTest(question=question):
                match = self.bot.predict_intent(question)
                self.assertEqual(match.tag, expected_tag)
                self.assertIn(match.reason, {"exact_match", "matched"})

    def test_common_typos_and_abbreviations_still_match(self):
        cases = {
            "wat r your featurs": "features",
            "how does this chatbt work": "how_it_works",
            "waht time r u open": "hours",
            "tell me a jock": "joke",
        }
        for question, expected_tag in cases.items():
            with self.subTest(question=question):
                match = self.bot.predict_intent(question)
                self.assertEqual(match.tag, expected_tag)

    def test_normal_demo_question_still_matches(self):
        match = self.bot.predict_intent("when are you open?")
        self.assertEqual(match.tag, "hours")

    def test_guard_can_be_disabled(self):
        bot = ChatBot(
            intents_path=TOPIC_DATASETS,
            randomize_responses=False,
            min_token_overlap=0.0,
            reject_unknown_content=False,
        )
        match = bot.predict_intent("what is bioluminescence")
        self.assertEqual(match.tag, "topic_bioluminescence")


class SynonymSpecificityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        intents = load_intents(LEGACY_DATASETS)
        train, _, _, _ = stratified_split(intents, 0.2, 42)
        cls.bot = ChatBot(intents=train, randomize_responses=False)

    def test_specific_original_match_survives_synonym_variants(self):
        cases = {
            "are turtles at risk": "topic_sea_turtles",
            "Find updates on the refugee crisis in the Middle East.": "route_search",
        }
        for message, expected_tag in cases.items():
            with self.subTest(message=message):
                self.assertEqual(self.bot.predict_intent(message).tag, expected_tag)

    def test_generic_short_pattern_does_not_steal_synonym_query(self):
        match = self.bot.predict_intent("why do some sea creatures shine")
        self.assertEqual(match.tag, "topic_bioluminescence")


if __name__ == "__main__":
    unittest.main()
