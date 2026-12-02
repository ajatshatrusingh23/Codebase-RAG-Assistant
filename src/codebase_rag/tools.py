"""Tools the agent can call. Output is plain text with line numbers, so the model can cite
exact lines, and every line shown is recorded for citation checking."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import psycopg

from .embeddings import Embedder
from .search import hybrid_search

SEARCH_RESULTS = 8
SEARCH_PREVIEW_LINES = 30
READ_MAX_LINES = 200
LIST_MAX_FILES = 300


def _schema(properties: dict[str, dict]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_code",
        "description": (
            "Search the repository with hybrid semantic + keyword search. Returns the best "
            f"matching code chunks (up to {SEARCH_RESULTS}) with file paths, line ranges and "
            "numbered lines. Accepts natural language or identifiers."
        ),
        "input_schema": _schema(
            {"query": {"type": "string", "description": "What to look for."}}
        ),
        "strict": True,
    },
    {
        "name": "read_file",
        "description": (
            f"Read lines start_line to end_line of a file, numbered (at most {READ_MAX_LINES} "
            "lines per call). Use it to see code around a search result."
        ),
        "input_schema": _schema(
            {
                "path": {"type": "string", "description": "File path as shown by other tools."},
                "start_line": {"type": "integer", "description": "First line, 1-based."},
                "end_line": {"type": "integer", "description": "Last line, inclusive."},
            }
        ),
        "strict": True,
    },
    {
        "name": "find_symbol",
        "description": (
            "Find where functions, methods or classes are defined by full or partial name, "
            "e.g. 'resolve_redirects' or 'Session.send'. Returns locations and first lines."
        ),
        "input_schema": _schema({"name": {"type": "string", "description": "Symbol name."}}),
        "strict": True,
    },
    {
        "name": "list_files",
        "description": (
            "List indexed files whose path starts with a prefix, with line counts. "
            "Use an empty prefix to list everything."
        ),
        "input_schema": _schema(
            {"prefix": {"type": "string", "description": "Path prefix, e.g. 'src/' or ''."}}
        ),
        "strict": True,
    },
]


class ToolError(Exception):
    """A tool call that the model can correct (bad path, bad range...)."""


class ToolContext:
    """Runs tools against one repository and remembers which lines the model has seen."""

    def __init__(
        self,
        conn: psycopg.Connection,
        repo_id: int,
        embedder: Embedder,
        candidates: int = 50,
        rrf_k: int = 60,
    ):
        self.conn = conn
        self.repo_id = repo_id
        self.embedder = embedder
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.seen: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._line_counts: dict[str, int] | None = None

    @property
    def line_counts(self) -> dict[str, int]:
        if self._line_counts is None:
            self._line_counts = dict(
                self.conn.execute(
                    "SELECT path, line_count FROM files WHERE repo_id = %s", (self.repo_id,)
                ).fetchall()
            )
        return self._line_counts

    def run(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Execute a tool call. Returns (output, is_error)."""
        handler = {
            "search_code": self.search_code,
            "read_file": self.read_file,
            "find_symbol": self.find_symbol,
            "list_files": self.list_files,
        }.get(name)
        if handler is None:
            return f"Unknown tool {name!r}.", True
        try:
            return handler(**arguments), False
        except ToolError as exc:
            return str(exc), True
        except TypeError as exc:  # wrong or missing arguments
            return f"Invalid arguments for {name}: {exc}", True

    def _numbered(self, path: str, start: int, lines: list[str]) -> str:
        if lines:
            self.seen[path].append((start, start + len(lines) - 1))
        return "\n".join(f"{start + i:>5} | {line}" for i, line in enumerate(lines))

    def search_code(self, query: str) -> str:
        if not query.strip():
            raise ToolError("query must not be empty")
        hits = hybrid_search(
            self.conn, self.repo_id, query, self.embedder, SEARCH_RESULTS, self.candidates,
            self.rrf_k,
        )
        if not hits:
            return "No results."
        blocks = []
        for number, hit in enumerate(hits, start=1):
            label = f"{hit.symbol} ({hit.kind})" if hit.symbol else hit.kind
            lines = hit.content.split("\n")
            shown = lines[:SEARCH_PREVIEW_LINES]
            block = [
                f"[{number}] {hit.location}  {label}",
                self._numbered(hit.path, hit.start_line, shown),
            ]
            if len(lines) > len(shown):
                block.append(
                    f"      ... lines {hit.start_line + len(shown)}-{hit.end_line} not shown;"
                    " use read_file to see them"
                )
            blocks.append("\n".join(block))
        return "\n\n".join(blocks)

    def read_file(self, path: str, start_line: int, end_line: int) -> str:
        path = path.strip().removeprefix("./")
        if path not in self.line_counts:
            name = path.rsplit("/", 1)[-1]
            similar = [p for p in self.line_counts if p.endswith("/" + name) or p == name][:5]
            hint = f" Did you mean: {', '.join(similar)}?" if similar else ""
            raise ToolError(f"{path} is not in the index.{hint}")
        total = self.line_counts[path]
        start = max(1, start_line)
        end = min(total, end_line, start + READ_MAX_LINES - 1)
        if start > end:
            raise ToolError(f"{path} has {total} lines; requested {start_line}-{end_line}.")
        content = self.conn.execute(
            "SELECT content FROM files WHERE repo_id = %s AND path = %s", (self.repo_id, path)
        ).fetchone()[0]
        lines = content.splitlines()[start - 1 : end]
        return f"{path} (lines {start}-{end} of {total})\n" + self._numbered(path, start, lines)

    def find_symbol(self, name: str) -> str:
        name = name.strip()
        if not name:
            raise ToolError("name must not be empty")
        pattern = "%" + name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        rows = self.conn.execute(
            "SELECT path, symbol, kind, min(start_line), max(end_line) FROM chunks"
            " WHERE repo_id = %s AND symbol ILIKE %s"
            " GROUP BY path, symbol, kind"
            " ORDER BY lower(symbol) = lower(%s) DESC, lower(symbol) LIKE '%%.' || lower(%s) DESC,"
            " length(symbol), path LIMIT 20",
            (self.repo_id, pattern, name, name),
        ).fetchall()
        if not rows:
            return f"No symbol matching {name!r}. Try search_code instead."
        out = []
        for path, symbol, kind, start, end in rows:
            first = self.conn.execute(
                "SELECT split_part(content, E'\\n', %s) FROM files"
                " WHERE repo_id = %s AND path = %s",
                (start, self.repo_id, path),
            ).fetchone()[0]
            out.append(
                f"{path}:{start}-{end}  {symbol} ({kind})\n"
                + self._numbered(path, start, [first])
            )
        return "\n".join(out)

    def list_files(self, prefix: str) -> str:
        paths = sorted(p for p in self.line_counts if p.startswith(prefix.strip()))
        if not paths:
            return f"No indexed files start with {prefix!r}."
        listing = "\n".join(f"{p} ({self.line_counts[p]} lines)" for p in paths[:LIST_MAX_FILES])
        if len(paths) > LIST_MAX_FILES:
            listing += f"\n... {len(paths) - LIST_MAX_FILES} more; use a longer prefix"
        return listing
