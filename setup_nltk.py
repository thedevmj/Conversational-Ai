"""One-time setup: download the NLTK data files used by the chatbot.

Usage: python setup_nltk.py
"""

from src.nltk_setup import RESOURCES, ensure_nltk_data, is_available

if __name__ == "__main__":
    print("Checking NLTK resources…")
    ensure_nltk_data(verbose=True)
    for resource in RESOURCES:
        status = "OK" if is_available(resource) else "missing (offline fallback active)"
        print(f"  {resource:<10} {status}")
