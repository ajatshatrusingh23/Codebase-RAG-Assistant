"""Retrieval evaluation: Recall@k and MRR@10 for vector, keyword and hybrid search.

The dataset names where each answer lives (a Python symbol, a line range or a whole file).
Symbols are resolved with the syntax tree of the indexed file, independently of the chunker,
so the eval also catches chunking mistakes. A retrieved chunk is relevant when it is in the
same file and overlaps an expected line range.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg
import yaml
from psycopg.types.json import Jsonb

from . import store
from .embeddings import Embedder
from .indexer import index_repo
from .repos import normalize_repo_url
from .search import Mode, SearchHit, search

RETRIEVERS: tuple[Mode, ...] = ("vector", "keyword", "hybrid")
DEPTH = 10  # results fetched per question; MRR is computed over this depth


class DatasetError(Exception):
    """The dataset is malformed or does not match the indexed repository."""


@dataclass(frozen=True)
class Target:
    path: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    text: str
    targets: tuple[Target, ...]


@dataclass
class RetrieverResult:
    retriever: str
    ranks: dict[str, int | None]  # question id -> rank of first relevant chunk

    def recall(self, k: int, ids: Sequence[str] | None = None) -> float:
        ids = list(self.ranks) if ids is None else list(ids)
        return sum(1 for q in ids if (r := self.ranks[q]) is not None and r <= k) / len(ids)

    def mrr(self) -> float:
        return sum(1 / r for r in self.ranks.values() if r is not None) / len(self.ranks)


def resolve_symbol(source: str, symbol: str) -> tuple[int, int]:
    """Line range of a module-level function/class or a Class.method, decorators included."""
    nodes: list[ast.stmt] = ast.parse(source).body
    node: ast.AST | None = None
    for name in symbol.split("."):
        node = next(
            (
                n for n in nodes
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and n.name == name
            ),
            None,
        )
        if node is None:
            raise DatasetError(f"symbol {symbol!r} not found")
        nodes = node.body
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    return start, node.end_lineno


def load_questions(conn: psycopg.Connection, repo_id: int, raw: list[dict]) -> list[Question]:
    contents = {
        path: (content, line_count)
        for path, content, line_count in conn.execute(
            "SELECT path, content, line_count FROM files WHERE repo_id = %s", (repo_id,)
        )
    }
    questions = []
    for item in raw:
        targets = []
        for expected in item["expected"]:
            path = expected["path"]
            if path not in contents:
                raise DatasetError(f"{item['id']}: {path} is not in the index")
            content, line_count = contents[path]
            if "symbol" in expected:
                start, end = resolve_symbol(content, expected["symbol"])
            elif "lines" in expected:
                start, end = expected["lines"]
            else:
                start, end = 1, line_count
            targets.append(Target(path, start, end))
        questions.append(Question(item["id"], item["category"], item["question"], tuple(targets)))
    return questions


def first_relevant_rank(hits: Sequence[SearchHit], targets: Sequence[Target]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        for t in targets:
            if hit.path == t.path and hit.start_line <= t.end_line and hit.end_line >= t.start_line:
                return rank
    return None


def paired_bootstrap(
    a: Sequence[bool], b: Sequence[bool], samples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Difference in hit rate (a - b) with a 95% paired bootstrap confidence interval."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(samples, len(diff)))].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_eval(
    conn: psycopg.Connection,
    embedder: Embedder,
    dataset_path: Path,
    data_dir: Path,
    k: int = 5,
    candidates: int = 50,
    rrf_k: int = 60,
) -> str:
    """Index the dataset's repository at its pinned ref, run every retriever, store and report."""
    dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    url, name = normalize_repo_url(dataset["repo"])
    repo = store.upsert_repo(conn, url, name, dataset["ref"])
    index_repo(conn, repo["id"], embedder, data_dir, dataset["ref"])
    repo = store.get_repo(conn, repo["id"])
    questions = load_questions(conn, repo["id"], dataset["questions"])

    results: dict[str, RetrieverResult] = {}
    for retriever in RETRIEVERS:
        ranks: dict[str, int | None] = {}
        retrieved: dict[str, list[dict]] = {}
        for q in questions:
            hits = search(conn, repo["id"], q.text, embedder, retriever, DEPTH, candidates, rrf_k)
            ranks[q.id] = first_relevant_rank(hits, q.targets)
            retrieved[q.id] = [
                {"path": h.path, "start_line": h.start_line, "end_line": h.end_line} for h in hits
            ]
        result = RetrieverResult(retriever, ranks)
        results[retriever] = result
        _store_run(conn, dataset["name"], repo, retriever, k, result, questions, retrieved,
                   {"embedding_model": embedder.name, "candidates": candidates, "rrf_k": rrf_k})

    return _report(dataset, repo, embedder, questions, results, k, candidates, rrf_k)


def _store_run(conn, dataset_name, repo, retriever, k, result, questions, retrieved, config):
    with conn.transaction():
        run_id = conn.execute(
            "INSERT INTO eval_runs (dataset, repo_id, commit_sha, retriever, k, questions,"
            " recall_at_k, mrr, config) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (dataset_name, repo["id"], repo["commit_sha"], retriever, k, len(questions),
             result.recall(k), result.mrr(), Jsonb(config)),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO eval_results (run_id, question_id, category, hit_rank, retrieved)"
                " VALUES (%s, %s, %s, %s, %s)",
                [(run_id, q.id, q.category, result.ranks[q.id], Jsonb(retrieved[q.id]))
                 for q in questions],
            )


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _report(dataset, repo, embedder, questions, results, k, candidates, rrf_k) -> str:
    categories = sorted({q.category for q in questions})
    by_category = {c: [q.id for q in questions if q.category == c] for c in categories}
    lines = [
        f"Dataset `{dataset['name']}`: {len(questions)} questions on {repo['name']}"
        f" @ `{repo['commit_sha'][:10]}` ({dataset['ref']}).",
        f"Embedding model `{embedder.name}`; {candidates} candidates per retriever;"
        f" RRF k = {rrf_k}.",
        "",
        "| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |",
        "|---|---|---|---|---|",
    ]
    for name, result in results.items():
        lines.append(
            f"| {name} | {_pct(result.recall(1))} | {_pct(result.recall(5))}"
            f" | {_pct(result.recall(10))} | {result.mrr():.3f} |"
        )
    lines += [
        "",
        f"Recall@{k} by question type:",
        "",
        "| Retriever | " + " | ".join(f"{c} (n={len(by_category[c])})" for c in categories) + " |",
        "|---|" + "---|" * len(categories),
    ]
    for name, result in results.items():
        cells = " | ".join(_pct(result.recall(k, by_category[c])) for c in categories)
        lines.append(f"| {name} | {cells} |")

    hits = {
        name: [(r := result.ranks[q.id]) is not None and r <= k for q in questions]
        for name, result in results.items()
    }
    lines.append("")
    for other in ("vector", "keyword"):
        diff, low, high = paired_bootstrap(hits["hybrid"], hits[other])
        lines.append(
            f"Hybrid minus {other}, Recall@{k}: {diff * 100:+.1f} points"
            f" (95% paired bootstrap CI {low * 100:+.1f} to {high * 100:+.1f})."
        )
    missed = [q.id for q in questions if not hits["hybrid"][questions.index(q)]]
    lines.append(f"Hybrid misses at {k}: {', '.join(missed) if missed else 'none'}.")
    return "\n".join(lines)
