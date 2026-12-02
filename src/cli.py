"""Terminal front-end: ``python -m src.cli``."""

from __future__ import annotations

import argparse

from .chatbot import ChatBot
from .datasets import DEFAULT_DATASETS

EXIT_COMMANDS = {"quit", "exit", "bye", "q"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the rule-based bot.")
    parser.add_argument(
        "--dataset", "--intents", dest="datasets", action="append", default=None,
        help="JSON/CSV file or folder of datasets; repeat this flag to add more",
    )
    parser.add_argument("--threshold", type=float, default=0.2,
                        help="Minimum similarity to accept a match (default: 0.2)")
    parser.add_argument("--debug", action="store_true",
                        help="Print the normalized text and match scores")
    args = parser.parse_args()

    bot = ChatBot(
        intents_path=args.datasets or DEFAULT_DATASETS,
        threshold=args.threshold,
    )

    print("=" * 60)
    print(" Simple AI Chatbot  (NLTK + TF-IDF)")
    print(f" {bot.pattern_count} example patterns | {len(bot.tags)} intents")
    print(" Type 'quit' to exit, 'debug' to toggle match details.")
    print("=" * 60)

    debug = args.debug
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if not message:
            continue
        if message.lower() in EXIT_COMMANDS:
            print("Bot: Goodbye! 👋")
            break
        if message.lower() == "debug":
            debug = not debug
            print(f"Debug output {'on' if debug else 'off'}.")
            continue

        if debug:
            print(bot.explain(message))

        print(f"Bot: {bot.respond(message)}")


if __name__ == "__main__":
    main()
