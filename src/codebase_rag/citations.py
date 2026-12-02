"""Find file:line citations in an answer and check each one.

A citation is verified when the file exists in the index, the lines exist in that file, and
every cited line was shown to the model by a tool while it answered (so it cannot cite code
it never saw).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

_CITATION = re.compile(
    r"(?<![\w/.:-])"
    r"(?P<path>(?:[\w.-]+/)*(?:[\w-][\w.-]*\.[A-Za-z0-9]+|Dockerfile|Makefile)|(?:[\w.-]+/)+[\w.-]+)"
    r":(?P<start>\d+)(?:\s*[-–]\s*(?P<end>\d+))?"
)


@dataclass(frozen=True)
class Citation:
    cited: str  # as written in the answer
    path: str  # repository path it resolved to (as written when unknown)
    start_line: int
    end_line: int
    exists: bool  # the file is indexed and the lines are inside it
    grounded: bool  # every cited line was shown to the model by a tool

    @property
    def verified(self) -> bool:
        return self.exists and self.grounded

    def as_dict(self) -> dict:
        return {**asdict(self), "verified": self.verified}


def merge_ranges(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _resolve(path: str, line_counts: Mapping[str, int]) -> str | None:
    """Exact path, or the single indexed path that ends with it (e.g. 'sessions.py')."""
    path = path.removeprefix("./")
    if path in line_counts:
        return path
    matches = [p for p in line_counts if p.endswith("/" + path)]
    return matches[0] if len(matches) == 1 else None


def check_citations(
    answer: str,
    line_counts: Mapping[str, int],
    seen: Mapping[str, Sequence[tuple[int, int]]],
) -> list[Citation]:
    """Citations in `answer`, in order of appearance, without duplicates."""
    citations: list[Citation] = []
    found: set[tuple[str, int, int]] = set()
    for match in _CITATION.finditer(answer):
        start = int(match["start"])
        end = int(match["end"] or start)
        start, end = min(start, end), max(start, end)
        resolved = _resolve(match["path"], line_counts)
        path = resolved or match["path"]
        if (path, start, end) in found:
            continue
        found.add((path, start, end))
        exists = resolved is not None and start >= 1 and end <= line_counts[resolved]
        grounded = exists and any(
            lo <= start and end <= hi for lo, hi in merge_ranges(seen.get(path, []))
        )
        citations.append(Citation(match.group(0), path, start, end, exists, grounded))
    return citations
