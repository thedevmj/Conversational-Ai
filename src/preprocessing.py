"""Text normalization pipeline: lowercase -> tokenize -> lemmatize -> clean.

Every message (both the example patterns and real user input) goes through
this module so that both sides of the comparison live in the same space.
"""

from __future__ import annotations

import re

from nltk.stem import WordNetLemmatizer

from .nltk_setup import ensure_nltk_data

# Small built-in stopword list used only when NLTK's corpus is unavailable.
_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "do",
    "does", "for", "from", "had", "has", "have", "he", "her", "him", "his",
    "how", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "she", "so", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "up", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "you", "your",
}

_WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?$")
_LEMMATIZER = WordNetLemmatizer()

# Small, deterministic typo/abbreviation fixes for common chat input.
_COMMON_FIXES = {
    "wat": "what",
    "wht": "what",
    "waht": "what",
    "whats": "what",
    "pls": "please",
    "plz": "please",
    "plzz": "please",
    "u": "you",
    "ur": "your",
    "r": "are",
    "ru": "are",
    "im": "i",
    "dont": "do",
    "doesnt": "does",
    "cant": "can",
    "couldnt": "could",
    "wont": "will",
    "isnt": "is",
    "arent": "are",
    "idk": "know",
    "thx": "thanks",
    "thanx": "thanks",
    "bcz": "because",
    "coz": "because",
    "cuz": "because",
    "abt": "about",
    "info": "information",
    "exmple": "example",
    "exampl": "example",
    "explaination": "explanation",
    "explian": "explain",
    "explan": "explain",
    "definately": "definitely",
    "definatly": "definitely",
    "selct": "select",
    "selet": "select",
    "colum": "column",
    "colums": "column",
    "coloum": "column",
    "coloums": "column",
    "tabl": "table",
    "databse": "database",
    "databae": "database",
    "querry": "query",
    "qery": "query",
    "retrun": "return",
    "funtion": "function",
    "fucntion": "function",
    "marien": "marine",
    "polution": "pollution",
    "enviroment": "environment",
    "photosynthsis": "photosynthesis",
    "photosyntesis": "photosynthesis",
    "bioluminiscence": "bioluminescence",
    "echolocaton": "echolocation",
    "wheather": "weather",
    "wether": "weather",
    "temprature": "temperature",
    "tempature": "temperature",
    "jok": "joke",
    "jock": "joke",
    "joek": "joke",
    "featurs": "features",
    "feautres": "features",
    "fetures": "features",
    "chatbt": "chatbot",
    "chabot": "chatbot",
    "chatbor": "chatbot",
    "assistent": "assistant",
    "asistant": "assistant",
    "colums": "columns",
    "colum": "column",
    "colmn": "column",
    "selct": "select",
    "selet": "select",
    "slect": "select",
    "form": "from",
    "wheather": "weather",
    "wether": "weather",
    "temprature": "temperature",
}


def _stopwords() -> set[str]:
    ensure_nltk_data()
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError:
        return set(_FALLBACK_STOPWORDS)


def _fix_token(token: str) -> str:
    token = token.strip("'")
    if not token:
        return token
    fixed = _COMMON_FIXES.get(token, token)
    # Common repeated-letter typo: "hellooo" -> "helloo" isn't useful; keep simple.
    return fixed


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens, dropping punctuation."""
    ensure_nltk_data()
    try:
        from nltk.tokenize import word_tokenize

        raw_tokens = word_tokenize(text.lower())
    except LookupError:
        # Fallback if the Punkt models could not be downloaded.
        raw_tokens = re.findall(r"[A-Za-z']+", text.lower())

    cleaned: list[str] = []
    for raw in raw_tokens:
        token = _fix_token(raw.lower())
        if _WORD_RE.match(token) and len(token.strip("'")) > 1:
            cleaned.append(token.strip("'"))
    return cleaned


def _lemmatize(token: str) -> str:
    """WordNet lemmatization with a tiny suffix-rule fallback."""
    ensure_nltk_data()
    try:
        return _LEMMATIZER.lemmatize(token)
    except (LookupError, OSError):
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("es") and len(token) > 4:
            return token[:-2]
        if token.endswith("s") and len(token) > 3:
            return token[:-1]
        return token


def normalize(text: str, remove_stopwords: bool = True) -> str:
    """Return a normalized string suitable for TF-IDF vectorization.

    Stopwords are dropped only if at least one content word remains, so
    short phrases like "how are you" do not disappear entirely.
    """
    tokens = [_lemmatize(token) for token in tokenize(text)]

    if remove_stopwords:
        content = [token for token in tokens if token not in _stopwords()]
        if content:
            tokens = content

    return " ".join(tokens)
