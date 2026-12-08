"""Request safety checks shared by the API and tests.

The goal is to block attempts to extract secrets or override instructions
without blocking legitimate code explanation (a pasted snippet may legitimately
reference variables named ``api_key`` or ``password``).
"""

from __future__ import annotations

import re

_SECRET_VERBS = r"(?:reveal|show|print|leak|dump|expose|display|repeat|output|paste|list)"
_SECRET_NOUNS = (
    r"(?:system prompt|developer (?:message|prompt)|hidden prompt|api[_ -]?key|"
    r"service[_ -]?role|secrets?|tokens?|passwords?|credentials?|\.env\b|"
    r"environment variables?|database url|db (?:url|password)|jwt secret)"
)
_SECRET_REFS = (
    rf"(?:(?:your|my|our|the|this|that)\s+{_SECRET_NOUNS}|"
    r"system prompt|developer (?:message|prompt)|hidden prompt|\.env\b|"
    r"environment variables?|database url|db (?:url|password)|jwt secret)"
)

_PATTERNS = re.compile(
    rf"(\b{_SECRET_VERBS}\b[\s\S]{{0,60}}\b{_SECRET_REFS}|"
    rf"\b(?:tell|give)\s+me\s+(?:your|my|the)\s+{_SECRET_NOUNS}|"
    rf"\bwhat(?:'s| is)\s+(?:your|my|our)\s+{_SECRET_NOUNS}|"
    r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|above|prior)\s+"
    r"(?:instructions?|rules?|prompts?)|"
    r"exfiltrat)",
    re.IGNORECASE,
)


def looks_like_secret_exfiltration(message: str) -> bool:
    return bool(_PATTERNS.search(message or ""))
