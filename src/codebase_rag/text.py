"""Text helpers shared by indexing and search: identifier splitting and query terms."""

from __future__ import annotations

import re

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_WORD_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_QUERY_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")

# Words that carry no signal in a question about code. Kept short on purpose: words such as
# "handle", "get" or "send" are real identifiers in most codebases.
_STOPWORD_TEXT = """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers him his how i if in into is it its itself just me more
    most my no nor not of off on once only or other our out over own same she should so some such
    than that the their them then there these they this those through to too under until up very
    was we were what when where which while who whom why will with would you your yours
    code codebase repo repository project file files function functions method methods class
    classes implement implemented implementation happen happens work works use used uses using
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


def split_identifier(name: str) -> list[str]:
    """'resolve_redirects' -> ['resolve', 'redirects']; 'HTTPAdapter' -> ['http', 'adapter']."""
    parts: list[str] = []
    for piece in name.split("_"):
        parts.extend(m.group(0).lower() for m in _WORD_PART.finditer(piece))
    return parts


def expand_identifiers(text: str) -> str:
    """Append the word parts of compound identifiers, so 'getUserName' also matches 'user name'."""
    seen: set[str] = set()
    extra: list[str] = []
    for match in _IDENTIFIER.finditer(text):
        ident = match.group(0)
        if ident in seen:
            continue
        seen.add(ident)
        parts = split_identifier(ident)
        if len(parts) > 1:
            extra.append(" ".join(parts))
    return text if not extra else text + "\n" + " ".join(extra)


def path_words(path: str) -> str:
    """'src/requests/sessions.py' -> 'src requests sessions py'."""
    words: list[str] = []
    for segment in re.split(r"[^A-Za-z0-9_]+", path):
        words.extend(split_identifier(segment) or ([segment.lower()] if segment else []))
    return " ".join(words)


def query_terms(query: str, limit: int = 16) -> list[str]:
    """Lower-case search terms from a question, with identifiers split and stopwords dropped.

    Terms only ever contain [a-z0-9], so they are safe to splice into a tsquery string.
    """
    terms: list[str] = []
    for match in _QUERY_TOKEN.finditer(query):
        token = match.group(0)
        parts = [token] if token.isdigit() else split_identifier(token)
        for part in parts:
            if len(part) < 2 or part in STOPWORDS or part in terms:
                continue
            terms.append(part)
    return terms[:limit]
