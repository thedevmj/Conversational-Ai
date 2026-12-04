"""Lightweight WordNet lookup for out-of-vocabulary query words.

The TF-IDF matcher silently drops words that never appeared in the training
patterns. That is usually safe, but it means a synonym can make a query
collapse onto the wrong short pattern (for example "shine" disappears and
"sea creatures" wins instead of the bioluminescence patterns). This module
supplies WordNet synonyms so the matcher can expand only the unknown words and
keep the rest of the query untouched.
"""

from __future__ import annotations

from functools import lru_cache

from .nltk_setup import ensure_nltk_data


@lru_cache(maxsize=4096)
def synonyms(token: str) -> frozenset[str]:
    """Return single-word WordNet synonyms for ``token``.

    Multi-word lemmas are skipped because the matcher works on single tokens.
    A missing WordNet corpus degrades to an empty set, so the chatbot keeps
    working offline.
    """
    ensure_nltk_data()
    try:
        from nltk.corpus import wordnet as wn

        names: set[str] = set()
        for synset in wn.synsets(token):
            for lemma in synset.lemmas():
                name = lemma.name().replace("_", " ").lower()
                if " " not in name and name.isalpha() and len(name) > 2:
                    names.add(name)
    except (LookupError, OSError):
        return frozenset()

    names.discard(token)
    return frozenset(names)
