"""Retrieval: pgvector similarity, Postgres full-text search, and hybrid fusion of the two.

Keyword scoring: Postgres' ts_rank has no inverse document frequency, so a word that appears
in every chunk (say "request" in an HTTP library) counts as much as a rare, telling one.
Each query term is therefore weighted by its BM25 IDF, computed from this repository's
chunks, and a term found in the path or symbol name (tsvector weight A) counts twice.

Hybrid: the vector and keyword result lists are merged with reciprocal rank fusion (RRF),
score(chunk) = sum over lists of 1 / (k + rank), which needs no score normalisation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import psycopg

from .embeddings import Embedder
from .text import query_terms

Mode = Literal["hybrid", "vector", "keyword"]

_COLUMNS = "c.id, c.path, c.symbol, c.kind, c.start_line, c.end_line, c.content"


@dataclass(frozen=True)
class SearchHit:
    chunk_id: int
    path: str
    symbol: str | None
    kind: str
    start_line: int
    end_line: int
    content: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # rank in each retriever's list

    @property
    def location(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"


def _hits(rows: list[tuple], retriever: str) -> list[SearchHit]:
    return [
        SearchHit(*row[:7], score=float(row[7]), ranks={retriever: rank})
        for rank, row in enumerate(rows, start=1)
    ]


def vector_search(
    conn: psycopg.Connection, repo_id: int, query_vector: np.ndarray, limit: int
) -> list[SearchHit]:
    with conn.transaction():
        # Search more of the HNSW graph than the default 40, and keep scanning when the
        # repo_id filter removes candidates (pgvector >= 0.8 iterative scans).
        conn.execute(f"SET LOCAL hnsw.ef_search = {max(100, limit * 2)}")
        conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
        rows = conn.execute(
            f"SELECT {_COLUMNS}, 1 - (c.embedding <=> %(v)s) AS score FROM chunks c"
            " WHERE c.repo_id = %(repo)s ORDER BY c.embedding <=> %(v)s LIMIT %(limit)s",
            {"v": query_vector, "repo": repo_id, "limit": limit},
        ).fetchall()
    return _hits(rows, "vector")


def bm25_idf(total: int, document_frequency: int) -> float:
    return math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))


def keyword_search(
    conn: psycopg.Connection, repo_id: int, query: str, limit: int
) -> list[SearchHit]:
    terms = query_terms(query)
    if not terms:
        return []

    # Document frequency of every term in one pass over the repository's chunks.
    counts = ", ".join(
        "count(*) FILTER (WHERE tsv @@ to_tsquery('english', %s))" for _ in terms
    )
    row = conn.execute(
        f"SELECT count(*), {counts} FROM chunks WHERE repo_id = %s", [*terms, repo_id]
    ).fetchone()
    total, frequencies = row[0], row[1:]
    weighted = [
        (term, bm25_idf(total, df)) for term, df in zip(terms, frequencies, strict=True) if df
    ]
    if not weighted:
        return []

    score_sql, params = [], []
    for term, idf in weighted:
        score_sql.append(
            "CASE WHEN c.tsv @@ to_tsquery('english', %s) THEN %s ELSE 0 END"
            " + CASE WHEN c.tsv @@ to_tsquery('english', %s) THEN %s ELSE 0 END"
        )
        params += [term, idf, f"{term}:A", idf]
    any_term = " | ".join(term for term, _ in weighted)
    rows = conn.execute(
        f"SELECT {_COLUMNS}, ({' + '.join(score_sql)})::float8 AS score FROM chunks c"
        " WHERE c.repo_id = %s AND c.tsv @@ to_tsquery('english', %s)"
        " ORDER BY score DESC, ts_rank_cd(c.tsv, to_tsquery('english', %s)) DESC, c.id"
        " LIMIT %s",
        [*params, repo_id, any_term, any_term, limit],
    ).fetchall()
    return _hits(rows, "keyword")


def rrf_fuse(
    rankings: Mapping[str, Sequence[int]], k: int = 60
) -> list[tuple[int, float, dict[str, int]]]:
    """Reciprocal rank fusion. Returns (id, score, {retriever: rank}) sorted best first."""
    scores: dict[int, float] = defaultdict(float)
    ranks: dict[int, dict[str, int]] = defaultdict(dict)
    for retriever, ids in rankings.items():
        for rank, item in enumerate(ids, start=1):
            scores[item] += 1.0 / (k + rank)
            ranks[item][retriever] = rank
    return sorted(
        ((item, scores[item], ranks[item]) for item in scores),
        key=lambda entry: (-entry[1], min(entry[2].values()), entry[0]),
    )


def hybrid_search(
    conn: psycopg.Connection,
    repo_id: int,
    query: str,
    embedder: Embedder,
    limit: int = 10,
    candidates: int = 50,
    rrf_k: int = 60,
) -> list[SearchHit]:
    vector_hits = vector_search(conn, repo_id, embedder.embed_query(query), candidates)
    keyword_hits = keyword_search(conn, repo_id, query, candidates)
    by_id = {hit.chunk_id: hit for hit in [*vector_hits, *keyword_hits]}
    fused = rrf_fuse(
        {
            "vector": [hit.chunk_id for hit in vector_hits],
            "keyword": [hit.chunk_id for hit in keyword_hits],
        },
        k=rrf_k,
    )
    return [
        replace(by_id[chunk_id], score=score, ranks=ranks)
        for chunk_id, score, ranks in fused[:limit]
    ]


def search(
    conn: psycopg.Connection,
    repo_id: int,
    query: str,
    embedder: Embedder,
    mode: Mode = "hybrid",
    limit: int = 10,
    candidates: int = 50,
    rrf_k: int = 60,
) -> list[SearchHit]:
    if mode == "vector":
        return vector_search(conn, repo_id, embedder.embed_query(query), limit)
    if mode == "keyword":
        return keyword_search(conn, repo_id, query, limit)
    return hybrid_search(conn, repo_id, query, embedder, limit, candidates, rrf_k)
