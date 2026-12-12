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
    rf"\bselect\s+(?:distinct\s+)?(?:\*|{_SQL_COLUMN}(?:\s*,\s*{_SQL_COLUMN})*)\s+from\s+(?!the\s+(?:list|menu|options|following|above|below|same)\b)(?:[\w.\"`\[\]]+)",
    re.IGNORECASE,
)
_SQL_SELECT_SHAPE_RE = re.compile(
    r"\bselect\b[\s\S]{0,200}?\bfrom\b",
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


_CODEBASE_RE = re.compile(
    r"\b("
    r"(?:your|our|the|this)\s+(?:source\s+code|implementation|codebase|code\s*base|repo|repository|project|app|bot|backend|frontend|server|api)|"
    r"this\s+(?:project|app|bot|repo|repository|codebase|code\s*base|backend|frontend|server|api)\b|"
    r"(?:codebase|code\s*base)\s+(?:structure|architecture|layout|overview|walkthrough)|"
    r"architecture\s+of\s+(?:this|the)\s+(?:project|app|bot|repo|repository|codebase|api)"
    r")\b",
    re.IGNORECASE,
)
_INTERNAL_FILE_REF_RE = re.compile(r"\b(api\.py|web/app/page\.tsx|src/(?:rag|llm|chatbot|datasets|safety|supabase_store|code_explain|conversation)\.py)\b", re.IGNORECASE)
_CODEBASE_ACTION_RE = re.compile(
    r"\b(explain|how|what|where|which|walk|show|tell|understand|work|works|built|structure|overview|endpoint|route|file|folder|handled|open|read|see|inspect)\b",
    re.IGNORECASE,
)


def looks_like_codebase_question(text: str) -> bool:
    """True when the user is asking about this app/project codebase internals."""
    msg = (text or "").strip()
    if not msg or "```" in msg:
        return False
    has_project_context = bool(_CODEBASE_RE.search(msg))
    has_internal_file_ref = bool(_INTERNAL_FILE_REF_RE.search(msg))
    if not (has_project_context or has_internal_file_ref):
        return False
    if not _CODEBASE_ACTION_RE.search(msg):
        # Still block direct "your source code / this repo" style probes.
        return bool(re.search(r"\b(source\s+code|implementation|codebase|repo|repository|project)\b", msg, re.IGNORECASE) and has_project_context)
    # Avoid blocking generic programming questions that merely mention a filename/path.
    if has_internal_file_ref and not has_project_context:
        return bool(re.search(
            r"\b(how\s+does|where\s+is|which\s+file|handled|works?\s+in|in\s+this\s+(?:project|app|repo|codebase)|explain|show|open|read|see|inspect)\b",
            msg,
            re.IGNORECASE,
        ))
    return True


_TYPO_FIXES = {
    "selct": "select", "selet": "select", "slect": "select",
    "form": "from", "frm": "from", "fron": "from",
    "whre": "where", "wher": "where", "were": "where",
    "gropu": "group", "gruop": "group",
    "oder": "order", "ordr": "order",
    "jion": "join", "jon": "join",
    "tabel": "table", "tabl": "table", "tble": "table",
    "colum": "column", "colums": "columns", "columns": "columns", "coulmn": "column",
    "databse": "database", "databae": "database",
    "updte": "update", "upate": "update",
    "delte": "delete", "delet": "delete",
    "inset": "insert", "isnert": "insert",
    "craete": "create", "crete": "create",
    "explaination": "explanation", "explian": "explain", "explan": "explain",
    "exmple": "example", "exampl": "example",
    "querry": "query", "qery": "query", "qeury": "query",
}


def _typo_normalized(text: str) -> str:
    """Light normalization for typo-tolerant SQL/code detection (no stopword removal)."""
    if not text:
        return ""
    raw = re.findall(r"[A-Za-z_']+", (text or "").lower())
    out = []
    for tok in raw:
        t = tok.strip("'")
        out.append(_TYPO_FIXES.get(t, t))
    return " ".join(out)


def looks_like_code_request(message: str) -> bool:
    """True when the user is asking to explain/review code or a database query."""
    text = (message or "").strip()
    if not text:
        return False
    norm = _typo_normalized(text)
    hay = f"{text}\n{norm}"
    if "```" in text or _SQL_SELECT_RE.search(hay) or _SQL_WRITE_RE.search(hay):
        return True
    if _EXPLAIN_RE.search(hay) and _REFERENCE_RE.search(hay):
        return True
    if _EXPLAIN_RE.search(hay) and _CODE_SIGNAL_RE.search(hay):
        return True
    # Codebase/repo explanation questions (specific to software project context).
    if _CODEBASE_RE.search(hay) and re.search(r"\b(explain|how|what|where|which|walk|show|tell|understand|work|works|built|structure)\b", hay, re.IGNORECASE):
        return True
    # Typoed SQL-like question/snippet (e.g. "selct all colums from table")
    # Require a SQL verb + a SQL-structure keyword (not bare "from") to avoid
    # false positives like "select the best option from the list".
    if re.search(r"\b(select|insert|update|delete|create|alter|drop|with)\b", norm) and re.search(r"\b(table|where|join|values|set|database|column|columns|row|group|order|by|query|into)\b", norm):
        return True
    if re.search(r"\bselect\b.+\bfrom\b.+\b\w+\b", norm) and re.search(r"[*=,()]|\b(where|join|group|order|limit|table|column|columns)\b", norm):
        return True
    return False


def _normalize_language(name: str) -> str:
    key = name.strip().lower().lstrip(".")
    return _LANGUAGE_ALIASES.get(key, key)


def detect_language(message: str) -> str:
    """Best-effort, deterministic language guess for a code/query message."""
    text = message or ""
    norm = _typo_normalized(text)
    hay = f"{text}\n{norm}"
    fence = _FENCE_RE.search(text)
    if fence and fence.group(1).strip():
        return _normalize_language(fence.group(1))

    if _SQL_SELECT_RE.search(hay) or _SQL_WRITE_RE.search(hay):
        return "sql"
    if re.search(r"\bsql\b", hay, re.IGNORECASE):
        return "sql"

    for language, pattern in _LANGUAGE_CHECKS:
        if pattern.search(hay):
            return language
    return ""


def _extract_fenced_code(message: str) -> str:
    match = re.search(r"```[a-zA-Z0-9_+-]*\s*\n?(.*?)```", message or "", re.DOTALL)
    return match.group(1).strip() if match else ""


_PROSE_TABLE_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "each", "every", "any",
    "all", "some", "one", "it", "its", "my", "your", "our", "their",
    "table", "tables", "database", "databases", "clause", "clauses",
    "menu", "list", "option", "options",
}

_SQL_STATEMENT_RE = re.compile(
    r"(?P<stmt>\b(?:select|with|insert|update|delete)\b[\s\S]*?(?:;|$))",
    re.IGNORECASE,
)


def _looks_like_real_sql(stmt: str) -> bool:
    s = (stmt or "").strip()
    if not s:
        return False
    # Must have SQL shape beyond a prose mention.
    if re.search(r"\bselect\s+(?:\*|[\w.\"`\[\]]+)\s+from\s+[\w.\"`\[\]]+", s, re.IGNORECASE):
        table = re.search(r"\bfrom\s+([\w.\"`\[\]]+)", s, re.IGNORECASE)
        if table:
            name = table.group(1).strip('"`[]').lower()
            if name in _PROSE_TABLE_WORDS:
                return False
        return True
    if _SQL_WRITE_RE.search(s):
        return True
    return False


def _extract_sql_candidates(message: str) -> list[str]:
    text = message or ""
    candidates: list[str] = []
    for m in re.finditer(r"```[a-zA-Z0-9_+-]*\s*\n?(.*?)```", text, re.DOTALL):
        block = (m.group(1) or "").strip()
        if block and (_SQL_SELECT_RE.search(block) or _SQL_WRITE_RE.search(block)):
            candidates.append(block)
    # Also look for inline SQL statements.
    for m in re.finditer(
        r"(?:(?<=[:\n])\s*|(?<=\.\s)|^)(?P<stmt>(?:select|with|insert\s+into|update\s+[\w.\"`\[\]]+\s+set|delete\s+from)\b[^;\n]*(?:;|$))",
        text,
        re.IGNORECASE | re.MULTILINE,
    ):
        stmt = " ".join(m.group("stmt").split()).strip()
        if stmt and _looks_like_real_sql(stmt):
            candidates.append(stmt)
    # Fallback: any select...from...; span
    for m in re.finditer(r"\bselect\b[\s\S]{0,300}?\bfrom\b[\s\S]{0,120}?(?:;|$)", text, re.IGNORECASE):
        stmt = " ".join(m.group(0).split()).strip()
        if _looks_like_real_sql(stmt):
            candidates.append(stmt)
    # Deduplicate preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for c in candidates:
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def explain_sql_locally(message: str) -> str:
    """Rule-based SQL explanation. Returns "" when no SQL clauses are found."""
    candidates = _extract_sql_candidates(message)
    if not candidates:
        raw = _extract_fenced_code(message) or (message or "")
        if _SQL_SELECT_RE.search(raw) or _SQL_WRITE_RE.search(raw):
            candidates = [raw]
    if not candidates:
        return ""

    parts: list[str] = []
    for idx, query in enumerate(candidates[:3]):
        explained = _explain_one_sql(query, include_preamble=(idx == 0))
        if explained:
            parts.append(explained)
    if parts:
        # If the message asked for an example and we only had one, add a concrete one.
        lower = (message or "").lower()
        if len(parts) == 1 and re.search(r"\b(example|sample)\b", lower) and not re.search(r"\bselect\b[\s\S]*\bfrom\b[\s\S]*\bselect\b", lower):
            parts.append(_sql_example_block())
    return "\n\n".join(parts)


def _sql_example_block() -> str:
    return (
        "Example:\n"
        "```sql\n"
        "-- all columns and rows\n"
        "SELECT * FROM jobs;\n\n"
        "-- specific columns\n"
        "SELECT name, department_name FROM employees;\n"
        "```\n"
        "- `SELECT *` means return every column.\n"
        "- `FROM jobs` tells SQL which table to read.\n"
        "- Listing columns (`name, department_name`) returns only those columns."
    )


def answer_sql_question_locally(message: str, *, history: list[dict[str, str]] | None = None) -> str:
    """Best-effort local answer for conceptual SQL questions/follow-ups."""
    text = " ".join((message or "").split()).strip()
    lower = text.lower()
    history_text = " ".join((m.get("content") or "") for m in (history or [])[-6:]).lower()
    combined = lower + "\n" + history_text

    # Direct explanation of a real SQL statement wins.
    explained = explain_sql_locally(text)
    if explained:
        return explained

    asks_example = bool(re.search(r"\b(example|sample|show me|give me)\b", lower))
    asks_syntax = bool(re.search(r"\bsyntax\b", lower))
    mentions_select = bool(re.search(r"\bselect\b", combined))
    mentions_all = bool(re.search(r"\b(all columns|all rows|everything|asterisk|\*\b)\b", combined))
    mentions_specific = bool(re.search(r"\b(specific columns|certain columns|some columns|particular columns|choose columns|pick columns)\b", combined))

    if mentions_select and (mentions_all or mentions_specific or asks_example or asks_syntax or "from" in combined):
        lines = [
            "Use `SELECT` to choose columns and `FROM` to choose the table.",
            "",
            "Example:",
            "```sql",
            "-- all columns and all rows",
            "SELECT * FROM jobs;",
            "",
            "-- specific columns only",
            "SELECT name, department_name FROM employees;",
            "```",
            "- `*` means every column.",
            "- `jobs` / `employees` are table names after `FROM`.",
            "- To limit rows, add `WHERE` (for example: `WHERE department_name = 'Sales'`).",
        ]
        return "\n".join(lines)

    if re.search(r"\bwhere\b", combined) and re.search(r"\bhaving\b", combined):
        return (
            "`WHERE` filters rows before grouping. `HAVING` filters groups after `GROUP BY`.\n\n"
            "Example:\n"
            "```sql\n"
            "SELECT department_name, COUNT(*) AS total\n"
            "FROM employees\n"
            "WHERE active = true\n"
            "GROUP BY department_name\n"
            "HAVING COUNT(*) > 5;\n"
            "```"
        )

    if re.search(r"\bjoin\b", combined):
        return (
            "A `JOIN` combines rows from related tables.\n\n"
            "Example:\n"
            "```sql\n"
            "SELECT e.name, d.department_name\n"
            "FROM employees e\n"
            "INNER JOIN departments d ON d.id = e.department_id;\n"
            "```\n"
            "- `INNER JOIN` keeps only matching rows.\n"
            "- `LEFT JOIN` keeps all rows from the left table."
        )

    if has_sql_word_or_context(lower, history_text):
        return (
            "I can help with that SQL question. Paste the query, or tell me the table/columns and I?ll show a concrete example."
        )
    return ""


def has_sql_word_or_context(lower: str, history_text: str) -> bool:
    return bool(
        re.search(r"\bsql\b|\bselect\b|\bfrom\b|\bwhere\b|\bjoin\b|\btable\b|\bcolumn\b|\bquery\b|\bstatement\b", lower)
        or re.search(r"\bsql\b|\bselect\b|\bfrom\b|\btable\b|\bcolumn\b|\bquery\b", history_text)
    )


def _explain_one_sql(query: str, *, include_preamble: bool = True) -> str:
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
    preamble = "This SQL query works like this:\n" if include_preamble else "Another SQL example in your message:\n"
    return preamble + "\n".join(bullets)
