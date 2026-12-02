"""Split source files into retrieval chunks that keep exact line ranges.

Python is split on its syntax tree (functions, methods, class bodies, module-level code).
Markdown and reStructuredText are split by heading. Every other language is split into
blocks that start at top-level definitions or blank lines. Long chunks become overlapping
windows, so no chunk is longer than MAX_CHUNK_LINES.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

MAX_CHUNK_LINES = 60
WINDOW_LINES = 50
WINDOW_OVERLAP = 10
TARGET_BLOCK_LINES = 40
MIN_BLOCK_LINES = 8


@dataclass(frozen=True)
class Chunk:
    kind: str  # function | method | class | module | section | block
    symbol: str | None
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    content: str


LANGUAGES = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".kts": "kotlin",
    ".scala": "scala", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".cs": "csharp", ".rb": "ruby", ".php": "php",
    ".swift": "swift", ".m": "objective-c", ".lua": "lua", ".r": "r", ".jl": "julia",
    ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hs": "haskell", ".dart": "dart",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".ps1": "powershell", ".sql": "sql",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "css", ".less": "css",
    ".vue": "vue", ".svelte": "svelte", ".md": "markdown", ".mdx": "markdown",
    ".rst": "rst", ".txt": "text", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
    ".json": "json", ".ini": "ini", ".cfg": "ini", ".proto": "protobuf", ".graphql": "graphql",
    ".tf": "terraform",
}
SPECIAL_FILES = {
    "Dockerfile": "dockerfile", "Makefile": "makefile", "CMakeLists.txt": "cmake",
    "Gemfile": "ruby", "Rakefile": "ruby", "Jenkinsfile": "groovy",
}
SKIP_DIRS = {
    "node_modules", "vendor", "dist", "build", ".git", "__pycache__", ".venv", "venv",
    "site-packages", ".tox", ".mypy_cache", ".pytest_cache", ".next", ".nuxt", "target",
    "coverage", ".gradle", "Pods",
}
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Pipfile.lock",
    "Cargo.lock", "composer.lock", "go.sum", "uv.lock", "Gemfile.lock", "bun.lockb",
}


def detect_language(path: str) -> str | None:
    """Language for an indexable file, or None for files that should be skipped."""
    p = PurePosixPath(path)
    if any(part in SKIP_DIRS for part in p.parts[:-1]):
        return None
    if p.name in SKIP_FILES or p.name.endswith((".min.js", ".min.css", ".map")):
        return None
    if p.name in SPECIAL_FILES:
        return SPECIAL_FILES[p.name]
    return LANGUAGES.get(p.suffix.lower())


def chunk_file(path: str, text: str, language: str) -> list[Chunk]:
    lines = text.splitlines()
    if not any(line.strip() for line in lines):
        return []
    if language == "python":
        chunks = _chunk_python(text, lines)
    elif language == "markdown":
        chunks = _chunk_sections(lines, _markdown_headings(lines))
    elif language == "rst":
        chunks = _chunk_sections(lines, _rst_headings(lines))
    else:
        chunks = _chunk_blocks(lines)
    return [piece for chunk in chunks for piece in _split_long(chunk, lines)]


# --- helpers ---------------------------------------------------------------------------


def _make(lines: list[str], kind: str, symbol: str | None, start: int, end: int) -> Chunk | None:
    """Chunk for lines start..end (1-based, inclusive) with blank edges trimmed."""
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    if start > end:
        return None
    return Chunk(kind, symbol, start, end, "\n".join(lines[start - 1 : end]))


def _add(out: list[Chunk], chunk: Chunk | None) -> None:
    if chunk is not None:
        out.append(chunk)


def _gaps(taken: list[tuple[int, int]], end: int, begin: int = 1) -> Iterator[tuple[int, int]]:
    """Line ranges in begin..end not covered by `taken`."""
    cursor = begin
    for start, stop in sorted(taken):
        if start > cursor:
            yield cursor, start - 1
        cursor = max(cursor, stop + 1)
    if cursor <= end:
        yield cursor, end


def _split_long(chunk: Chunk, lines: list[str]) -> list[Chunk]:
    if chunk.end_line - chunk.start_line + 1 <= MAX_CHUNK_LINES:
        return [chunk]
    pieces: list[Chunk] = []
    start = chunk.start_line
    while True:
        end = min(start + WINDOW_LINES - 1, chunk.end_line)
        if chunk.end_line - end < WINDOW_OVERLAP:  # fold a short tail into this window
            end = chunk.end_line
        _add(pieces, _make(lines, chunk.kind, chunk.symbol, start, end))
        if end >= chunk.end_line:
            return pieces
        start = end - WINDOW_OVERLAP + 1


# --- Python --------------------------------------------------------------------------------

_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


def _definition_start(node: ast.AST, lines: list[str], floor: int) -> int:
    """First line of a definition, including decorators and the comment block right above it."""
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    while start - 1 >= floor and lines[start - 2].lstrip().startswith("#"):
        start -= 1
    return start


def _chunk_python(text: str, lines: list[str]) -> list[Chunk]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return _chunk_blocks(lines)

    chunks: list[Chunk] = []
    taken: list[tuple[int, int]] = []
    previous_end = 0
    for node in tree.body:
        end = node.end_lineno or node.lineno
        if isinstance(node, _FUNCTION_NODES):
            start = _definition_start(node, lines, floor=previous_end + 1)
            _add(chunks, _make(lines, "function", node.name, start, end))
            taken.append((start, end))
        elif isinstance(node, ast.ClassDef):
            start = _definition_start(node, lines, floor=previous_end + 1)
            chunks.extend(_chunk_python_class(node, lines, start, end))
            taken.append((start, end))
        previous_end = end

    # Imports, constants and scripts between the definitions.
    for start, end in _gaps(taken, len(lines)):
        _add(chunks, _make(lines, "module", None, start, end))
    return sorted(chunks, key=lambda c: c.start_line)


def _chunk_python_class(node: ast.ClassDef, lines: list[str], start: int, end: int) -> list[Chunk]:
    methods = [child for child in node.body if isinstance(child, _FUNCTION_NODES)]
    if not methods:
        chunk = _make(lines, "class", node.name, start, end)
        return [chunk] if chunk else []

    out: list[Chunk] = []
    taken: list[tuple[int, int]] = []
    previous_end = node.lineno
    for child in node.body:
        child_end = child.end_lineno or child.lineno
        if isinstance(child, _FUNCTION_NODES):
            method_start = _definition_start(child, lines, floor=previous_end + 1)
            _add(out, _make(lines, "method", f"{node.name}.{child.name}", method_start, child_end))
            taken.append((method_start, child_end))
        previous_end = child_end

    # Class statement, docstring and class attributes.
    for gap_start, gap_end in _gaps(taken, end, begin=start):
        _add(out, _make(lines, "class", node.name, gap_start, gap_end))
    return out


# --- Markdown / reStructuredText -----------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+_.:])\1{2,}\s*$")


def _markdown_headings(lines: list[str]) -> list[tuple[int, int, str]]:
    headings, in_fence = [], False
    for number, line in enumerate(lines, start=1):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        match = None if in_fence else _MD_HEADING.match(line)
        if match:
            headings.append((number, len(match.group(1)), match.group(2).strip()))
    return headings


def _rst_headings(lines: list[str]) -> list[tuple[int, int, str]]:
    headings: list[tuple[int, int, str]] = []
    levels: list[str] = []
    for index in range(len(lines) - 1):
        title, underline = lines[index], lines[index + 1]
        if (
            title.strip()
            and not _RST_UNDERLINE.match(title)
            and _RST_UNDERLINE.match(underline)
            and len(underline.rstrip()) >= len(title.rstrip())
        ):
            char = underline.strip()[0]
            if char not in levels:
                levels.append(char)
            headings.append((index + 1, levels.index(char) + 1, title.strip()))
    return headings


def _chunk_sections(lines: list[str], headings: list[tuple[int, int, str]]) -> list[Chunk]:
    if not headings:
        return _chunk_blocks(lines)
    out: list[Chunk] = []
    if headings[0][0] > 1:
        _add(out, _make(lines, "section", None, 1, headings[0][0] - 1))
    stack: list[tuple[int, str]] = []
    for index, (line_number, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        end = headings[index + 1][0] - 1 if index + 1 < len(headings) else len(lines)
        symbol = " > ".join(t for _, t in stack)[:200]
        _add(out, _make(lines, "section", symbol, line_number, end))
    return out


# --- everything else -----------------------------------------------------------------------

_DEFINITION = re.compile(
    r"^(?:export\s+)?(?:default\s+)?"
    r"(?:(?:public|private|protected|internal|static|final|abstract|async|override|virtual"
    r"|pub(?:\([^)]*\))?|unsafe|extern|inline|sealed|data|open)\s+)*"
    r"(?:function\*?|class|interface|trait|struct|enum|impl|fn|func|def|module|namespace"
    r"|object|type|record)\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)"
)
_ASSIGNED_FUNCTION = re.compile(
    r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?"
    r"(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][\w$]*\s*=>)"
)


def _definition_name(line: str) -> str | None:
    stripped = line.strip()
    match = _DEFINITION.match(stripped) or _ASSIGNED_FUNCTION.match(stripped)
    return match.group(1) if match else None


def _chunk_blocks(lines: list[str]) -> list[Chunk]:
    """Blocks that start at top-level definitions or blank lines, capped at MAX_CHUNK_LINES."""
    out: list[Chunk] = []
    start, total = 1, len(lines)
    for number in range(1, total + 1):
        length = number - start + 1
        following = lines[number] if number < total else ""
        next_is_definition = (
            following[:1] not in ("", " ", "\t") and _definition_name(following) is not None
        )
        if (
            number == total
            or (next_is_definition and length >= MIN_BLOCK_LINES)
            or (length >= TARGET_BLOCK_LINES and not lines[number - 1].strip())
            or length >= MAX_CHUNK_LINES
        ):
            block = lines[start - 1 : number]
            symbol = next((name for name in map(_definition_name, block) if name), None)
            _add(out, _make(lines, "block", symbol, start, number))
            start = number + 1
    return out
