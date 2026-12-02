"""Database access for repositories and their indexing runs."""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.rows import dict_row

_REPO_COLUMNS = (
    "id, url, name, ref, status, commit_sha, embedding_model, error, created_at, indexed_at"
)


def _one(conn: psycopg.Connection, sql: str, params: Any = None) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchone()


def _all(conn: psycopg.Connection, sql: str, params: Any = None) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchall()


def upsert_repo(conn: psycopg.Connection, url: str, name: str, ref: str | None) -> dict:
    """Register a repository (one row per URL). A new ref replaces the tracked ref."""
    return _one(
        conn,
        f"INSERT INTO repos (url, name, ref) VALUES (%s, %s, coalesce(%s, ''))"
        f" ON CONFLICT (url) DO UPDATE SET ref = coalesce(%s, repos.ref)"
        f" RETURNING {_REPO_COLUMNS}",
        (url, name, ref, ref),
    )


def get_repo(conn: psycopg.Connection, repo_id: int) -> dict | None:
    return _one(conn, f"SELECT {_REPO_COLUMNS} FROM repos WHERE id = %s", (repo_id,))


def find_repo(conn: psycopg.Connection, key: str) -> dict | None:
    """Look a repository up by id, URL or owner/name."""
    if key.isdigit():
        return get_repo(conn, int(key))
    return _one(
        conn,
        f"SELECT {_REPO_COLUMNS} FROM repos WHERE url = %s OR lower(name) = lower(%s)"
        " ORDER BY id LIMIT 1",
        (key.rstrip("/").removesuffix(".git"), key),
    )


def list_repos(conn: psycopg.Connection) -> list[dict]:
    return _all(
        conn,
        f"SELECT {_REPO_COLUMNS},"
        " (SELECT count(*) FROM files f WHERE f.repo_id = repos.id) AS files,"
        " (SELECT count(*) FROM chunks c WHERE c.repo_id = repos.id) AS chunks"
        " FROM repos ORDER BY id",
    )


def index_runs(conn: psycopg.Connection, repo_id: int, limit: int = 20) -> list[dict]:
    return _all(
        conn,
        "SELECT id, status, ref, commit_sha, files_scanned, files_added, files_changed,"
        " files_deleted, files_unchanged, chunks_embedded, duration_ms, error, started_at,"
        " finished_at FROM index_runs WHERE repo_id = %s ORDER BY id DESC LIMIT %s",
        (repo_id, limit),
    )
