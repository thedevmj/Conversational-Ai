"""Deterministic detection and local explanations for code and SQL queries.

Intent routing stays local: this module decides whether a message is a request
to explain code/query text, guesses the language, and can explain SQL clauses
without an LLM. Free-form code explanations are phrased by the optional LLM.
"""

from __future__ import annotations

import re

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)")
_EXPLAIN_RE = re.compile(
    r"\b(explain|what does|what is wrong|debug|review|refactor|fix|"
    r"why (?:does|is)|how does|walk me through|understand)\b",
    re.IGNORECASE,
)
_REFERENCE_RE = re.compile(
    r"\b(?:this|my|the following|that)\s+(?:code|script|program|query|function|snippet|statement)\b",
    re.IGNORECASE,
)
_SQL_NAME = (
    r"(?!(?:from|and|or|the|to|any|all|me|it|that|this|is|are|was|were)\b)"
    r"[\w.\"`\[\]]+"
)
_SQL_COLUMN = rf"(?:{_SQL_NAME}|\w+\s*\([^)]*\))(?:\s+(?:as\s+)?{_SQL_NAME})?"
_SQL_SELECT_RE = re.compile(
    rf"\bselect\s+(?:distinct\s+)?(?:\*|{_SQL_COLUMN}(?:\s*,\s*{_SQL_COLUMN})*)\s+from\b",
    re.IGNORECASE,
)
_SQL_WRITE_RE = re.compile(
    r"\b(?:insert\s+into|update\s+[\w.\"`\[\]]+\s+set|delete\s+from|"
    r"create\s+(?:table|index|view)|alter\s+table|drop\s+table|truncate\s+table)\b",
    re.IGNORECASE,
)
_CODE_SIGNAL_RE = re.compile(
    r"(?:;|\{|\}|=>|->|::|#include|</|/>|"
    r"\bdef\s+\w+\s*\(|\bclass\s+\w+|\bfunction\s+\w*\s*\(|\bimport\s+[\w.]+|"
    r"\bfrom\s+[\w.]+\s+import\b|\bconsole\.log\s*\(|\bprint\s*\(|\bSystem\.out\.|"
    r"==|!=|&&|\|\||\+=|-=|\*=|/=|"
    r"\b(?:const|let|var)\s+\w+\s*=|\breturn\s+[\w\"'`(\[])"
)

_LANGUAGE_ALIASES = {
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "golang": "go",
    "sh": "bash",
    "shell": "bash",
    "ps1": "powershell",
    "cs": "csharp",
    "c#": "csharp",
    "c++": "cpp",
}

_LANGUAGE_CHECKS: list[tuple[str, re.Pattern[str]]] = [
    ("php", re.compile(r"<\?php", re.IGNORECASE)),
    ("html", re.compile(r"<!doctype html|<html\b|</[a-z][\w-]*>", re.IGNORECASE)),
    ("typescript", re.compile(r"\binterface\s+\w+|\b(?:const|let)\s+\w+\s*:\s*(?:string|number|boolean)")),
    ("javascript", re.compile(r"\b(?:const|let|var)\s+\w+\s*=|=>|\bconsole\.log\s*\(|\bfunction\s*\w*\s*\(")),
    ("java", re.compile(r"\bpublic\s+(?:static\s+)?(?:class|void)\b|\bSystem\.out\.")),
    ("csharp", re.compile(r"\bConsole\.WriteLine\b|\busing\s+System\b")),
    ("go", re.compile(r"\bpackage\s+main\b|\bfunc\s+\w+\s*\(|\bfmt\.")),
    ("rust", re.compile(r"\bfn\s+\w+\s*\(|\blet\s+mut\b|\bprintln!")),
    ("python", re.compile(r"\bdef\s+\w+\s*\(|\bimport\s+[\w.]+|\bfrom\s+[\w.]+\s+import\b|\bprint\s*\(|__name__\s*==")),
    ("ruby", re.compile(r"\bputs\s+|\bdef\s+\w+\b")),
    ("bash", re.compile(r"#!\s*/bin/(?:ba)?sh|\becho\s+|\$\{?\w+")),
]

_SQL_CLAUSE_SPECS: list[tuple[str, re.Pattern[str], str]] = [
    ("select", re.compile(r"\bselect\b", re.IGNORECASE), "picks the columns or expressions to return"),
    ("from", re.compile(r"\bfrom\b", re.IGNORECASE), "names the table(s) the data comes from"),
    ("where", re.compile(r"\bwhere\b", re.IGNORECASE), "filters individual rows before grouping"),
    ("group by", re.compile(r"\bgroup\s+by\b", re.IGNORECASE), "collapses rows into groups for aggregate functions"),
    ("having", re.compile(r"\bhaving\b", re.IGNORECASE), "filters groups after aggregation"),
    ("order by", re.compile(r"\border\s+by\b", re.IGNORECASE), "sorts the final result"),
    ("limit", re.compile(r"\blimit\b|\btop\s+\d+", re.IGNORECASE), "caps how many rows come back"),
    ("offset", re.compile(r"\boffset\b", re.IGNORECASE), "skips rows before returning the rest"),
    ("distinct", re.compile(r"\bdistinct\b", re.IGNORECASE), "removes duplicate rows from the result"),
    ("with", re.compile(r"\bwith\s+\w+\s+as\s*\(", re.IGNORECASE), "defines a common table expression (CTE) that later parts reuse"),
    ("insert", re.compile(r"\binsert\s+into\b", re.IGNORECASE), "adds new rows to a table"),
    ("update", re.compile(r"\bupdate\b", re.IGNORECASE), "changes existing rows; without WHERE it changes every row"),
    ("delete", re.compile(r"\bdelete\s+from\b", re.IGNORECASE), "removes rows; without WHERE it removes every row"),
    ("union", re.compile(r"\bunion\b", re.IGNORECASE), "combines the results of two SELECTs (UNION ALL keeps duplicates)"),
]

_JOIN_SPECS: list[tuple[str, re.Pattern[str], str]] = [
    ("left join", re.compile(r"\bleft\s+(?:outer\s+)?join\b", re.IGNORECASE), "keeps every row from the left table and fills NULLs when the right side has no match"),
    ("right join", re.compile(r"\bright\s+(?:outer\s+)?join\b", re.IGNORECASE), "keeps every row from the right table and fills NULLs when the left side has no match"),
    ("full join", re.compile(r"\bfull\s+(?:outer\s+)?join\b", re.IGNORECASE), "keeps unmatched rows from both tables"),
    ("inner join", re.compile(r"\binner\s+join\b", re.IGNORECASE), "keeps only rows whose join keys match in both tables"),
    ("join", re.compile(r"\bjoin\b", re.IGNORECASE), "combines rows from another table using a matching condition (a plain JOIN is an INNER JOIN)"),
]


def looks_like_code_request(message: str) -> bool:
    """True when the user is asking to explain/review code or a database query."""
    text = (message or "").strip()
    if not text:
        return False
    if "```" in text or _SQL_SELECT_RE.search(text) or _SQL_WRITE_RE.search(text):
        return True
    if _EXPLAIN_RE.search(text) and _REFERENCE_RE.search(text):
        return True
    return bool(_EXPLAIN_RE.search(text) and _CODE_SIGNAL_RE.search(text))


def _normalize_language(name: str) -> str:
    key = name.strip().lower().lstrip(".")
    return _LANGUAGE_ALIASES.get(key, key)


def detect_language(message: str) -> str:
    """Best-effort, deterministic language guess for a code/query message."""
    text = message or ""
    fence = _FENCE_RE.search(text)
    if fence and fence.group(1).strip():
        return _normalize_language(fence.group(1))

    if _SQL_SELECT_RE.search(text) or _SQL_WRITE_RE.search(text):
        return "sql"
    if re.search(r"\bsql\b", text, re.IGNORECASE):
        return "sql"

    for language, pattern in _LANGUAGE_CHECKS:
        if pattern.search(text):
            return language
    return ""


def _extract_fenced_code(message: str) -> str:
    match = re.search(r"```[a-zA-Z0-9_+-]*\s*\n?(.*?)```", message or "", re.DOTALL)
    return match.group(1).strip() if match else ""


def explain_sql_locally(message: str) -> str:
    """Rule-based SQL explanation. Returns "" when no SQL clauses are found."""
    query = _extract_fenced_code(message) or (message or "")
    if not (_SQL_SELECT_RE.search(query) or _SQL_WRITE_RE.search(query)):
        return ""

    found: list[tuple[int, str, str]] = []
    for label, pattern, explanation in _SQL_CLAUSE_SPECS:
        match = pattern.search(query)
        if match:
            found.append((match.start(), label, explanation))

    has_typed_join = any(
        pattern.search(query) for label, pattern, _ in _JOIN_SPECS if label != "join"
    )
    for label, pattern, explanation in _JOIN_SPECS:
        match = pattern.search(query)
        if not match:
            continue
        # Do not add the generic JOIN bullet when a typed JOIN already matched.
        if label == "join" and has_typed_join:
            continue
        found.append((match.start(), label, explanation))

    if not found:
        return ""

    # Keep one bullet per clause, in the order the clauses appear.
    seen: set[str] = set()
    ordered: list[tuple[int, str, str]] = []
    for position, label, explanation in sorted(found, key=lambda item: item[0]):
        if label in seen:
            continue
        seen.add(label)
        ordered.append((position, label, explanation))

    bullets: list[str] = []
    select_columns = re.search(r"\bselect\s+(.*?)\s+from\b", query, re.IGNORECASE | re.DOTALL)
    columns = " ".join(select_columns.group(1).split()) if select_columns else ""
    table = re.search(r"\bfrom\s+([\w.\"`\[\]]+)", query, re.IGNORECASE)

    for _position, label, explanation in ordered[:10]:
        name = label.upper()
        if label == "select" and columns and columns != "*":
            bullets.append(f"- {name}: returns {columns[:120]}.")
        elif label == "from" and table:
            bullets.append(f"- {name}: reads from `{table.group(1)}`; it {explanation}.")
        else:
            bullets.append(f"- {name}: {explanation}.")

    aggregates = sorted(
        {m.group(1).upper() for m in re.finditer(r"\b(count|sum|avg|min|max)\s*\(", query, re.IGNORECASE)}
    )
    if aggregates:
        bullets.append(
            f"- Aggregates: {', '.join(aggregates)} summarize many rows into one value per group."
        )
    if re.search(r"\(\s*select\b", query, re.IGNORECASE):
        bullets.append("- Subquery: the inner SELECT runs as part of the outer query.")

    if _SQL_SELECT_RE.search(query):
        bullets.append(
            "- Execution order: FROM/JOIN -> WHERE -> GROUP BY -> HAVING -> SELECT -> ORDER BY -> LIMIT."
        )

    if not bullets:
        return ""
    return "This SQL query works like this:\n" + "\n".join(bullets)
