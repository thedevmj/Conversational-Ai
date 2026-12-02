"""Download three small Kaggle intent datasets and convert them for this bot.

Run from the project root:
    python scripts/import_kaggle_datasets.py

Each public dataset is downloaded without credentials from Kaggle's public
API, then mapped to ``tag,pattern,response`` rows in ``data/``. Tags are
prefixed so they cannot collide with the hand-written intents.json.
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DATASETS = [
    {
        "url": "https://www.kaggle.com/api/v1/datasets/download/"
        "teddybrown414/data-for-classifying-intent-of-query",
        "member": "query_intents.csv",
        "text": "text",
        "label": "topic",
        "prefix": "route_",
        "limit": 40,
        "output": "kaggle_query_intents.csv",
        "responses": {
            "image": "I'd route that to an image generator. Describe the picture you want.",
            "search": "That needs a web search — try a search engine with those keywords.",
            "scraper": "That looks like a URL. A web scraper would be the right tool.",
            "wikipedia": "That's an encyclopedia question. Wikipedia is a good place to look.",
            "chat": "Let's chat! What would you like to talk about?",
        },
    },
    {
        "url": "https://www.kaggle.com/api/v1/datasets/download/"
        "yasirali646/email-intent-classification",
        "member": "email_intent.csv",
        "text": "email",
        "label": "intent",
        "prefix": "email_",
        "limit": 120,
        "output": "kaggle_email_intents.csv",
        "responses": {
            "request": "Noted — in a real app this would be sent to the team.",
            "complaint": "I'm sorry about that. This would normally be escalated to support.",
            "inquiry": "Here's the information you asked for (demo reply).",
            "feedback": "Thanks for sharing your feedback!",
        },
    },
    {
        "url": "https://www.kaggle.com/api/v1/datasets/download/"
        "kappubhardwaj/intent-classifier-csv",
        "member": "synthetic_intent_dataset.csv",
        "text": "query",
        "label": "intent",
        "prefix": "shop_",
        "limit": 80,
        "output": "kaggle_shop_intents.csv",
        "responses": {
            "cancel_order": "I can help cancel that order.",
            "shipping_delay": "Sorry about the delay — I'd check the tracking details.",
            "exchange": "I can start an exchange for you.",
            "refund": "Refunds are usually processed within a few business days.",
            "gift_card_query": "Gift card details are available in your account.",
            "order_status": "Let me check the status of that order for you.",
            "damaged_product": "I'm sorry the item arrived damaged. We can replace it.",
            "complaint": "I'm sorry to hear that. Let me pass this to support.",
            "payment_issue": "Let's sort out the payment problem.",
            "technical_issue": "Try refreshing first, then describe the error you see.",
            "change_address": "I can help update the delivery address.",
            "return": "You can return unused items within the return window.",
            "wrong_item_received": "I'm sorry you got the wrong item. We'll fix that.",
            "invoice_request": "Your invoice is available in your account.",
            "product_not_received": "I'll check where your package is.",
            "account_issue": "I can help with account access. Try resetting your password or checking your profile settings.",
            "feedback": "Thanks for the feedback - that helps us improve.",
            "product_query": "I can answer product questions. Tell me which product and what you would like to know.",
            "others": "Tell me a bit more and I'll do my best to help.",
        },
    },
]


def fetch_member(url: str, member: str) -> io.TextIOWrapper:
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        names = zipped.namelist()
        match = next((name for name in names if name.endswith(member)), None)
        if match is None:
            raise ValueError(f"{member} not found in {names}")
        return io.TextIOWrapper(zipped.open(match), encoding="utf-8-sig")


def convert(config: dict) -> tuple[int, int]:
    counts: dict[str, int] = {}
    rows: list[tuple[str, str, str]] = []

    with fetch_member(config["url"], config["member"]) as handle:
        for row in csv.DictReader(handle):
            text = (row.get(config["text"]) or "").strip()
            label = (row.get(config["label"]) or "").strip()
            if not text or not label:
                continue

            tag = config["prefix"] + label.replace(" ", "_")
            if counts.get(tag, 0) >= config["limit"]:
                continue

            response = config["responses"].get(
                label, "Tell me a bit more and I'll do my best to help."
            )
            if (tag, text, response) in rows:
                continue
            rows.append((tag, text, response))
            counts[tag] = counts.get(tag, 0) + 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output = DATA_DIR / config["output"]
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["tag", "pattern", "response"])
        writer.writerows(rows)

    return len(rows), len(counts)


def main() -> None:
    for config in DATASETS:
        rows, intents = convert(config)
        print(f"{config['output']}: {rows} patterns, {intents} intents")
    print("Done. Restart the API to load the new datasets.")


if __name__ == "__main__":
    sys.exit(main())
