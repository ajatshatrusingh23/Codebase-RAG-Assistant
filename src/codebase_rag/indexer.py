"""Incremental indexing: only new or changed files are chunked and embedded.

Each file's content hash is stored. On re-index, files whose hash is unchanged keep their
chunks and vectors; changed files are re-chunked and re-embedded; files that disappeared
are deleted (their chunks cascade). Switching the embedding model re-embeds everything.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import psycopg

from .chunking import chunk_file
from .embeddings import Embedder, embedding_text
from .repos import SourceFile, checkout, collect_files
from .text import expand_identifiers, path_words, split_identifier

log = logging.getLogger(__name__)

# pg_advisory_lock(namespace, repo_id) keeps two index runs of one repository apart.
_LOCK_NAMESPACE = 7231
_FILES_PER_BATCH = 32

_INSERT_CHUNK = """
INSERT INTO chunks (repo_id, file_id, path, kind, symbol, start_line, end_line, content,
                    embedding, tsv)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,
        setweight(to_tsvector('english', %s), 'A') || setweight(to_tsvector('english', %s), 'B'))
"""


class IndexingInProgress(Exception):
    """Another process is already indexing this repository."""


@dataclass
class IndexStats:
    commit_sha: str = ""
    files_scanned: int = 0
    files_added: int = 0
    files_changed: int = 0
    files_deleted: int = 0
    files_unchanged: int = 0
    chunks_embedded: int = 0
    duration_ms: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def head_text(path: str, symbol: str | None) -> str:
    """Words from the path and symbol name; weighted highest in full-text ranking."""
    words = [path_words(path)]
    if symbol:
        words += [" ".join(split_identifier(symbol)), symbol]
    return " ".join(words)


def index_repo(
    conn: psycopg.Connection,
    repo_id: int,
    embedder: Embedder,
    data_dir: Path,
    ref: str | None = None,
    max_file_bytes: int = 400_000,
) -> IndexStats:
    """Bring the index for `repo_id` up to date with `ref` (default: the repo's stored ref).

    `conn` must be in autocommit mode: every file is written in its own transaction, so an
    interrupted run leaves a consistent index that the next run finishes.
    """
    locked = conn.execute(
        "SELECT pg_try_advisory_lock(%s, %s)", (_LOCK_NAMESPACE, repo_id)
    ).fetchone()[0]
    if not locked:
        raise IndexingInProgress(f"repository {repo_id} is already being indexed")

    started = time.monotonic()
    run_id = None
    try:
        row = conn.execute(
            "SELECT url, ref, embedding_model FROM repos WHERE id = %s", (repo_id,)
        ).fetchone()
        if row is None:
            raise ValueError(f"repository {repo_id} does not exist")
        url, stored_ref, stored_model = row
        target_ref = stored_ref if ref is None else ref

        run_id = conn.execute(
            "INSERT INTO index_runs (repo_id, ref) VALUES (%s, %s) RETURNING id",
            (repo_id, target_ref),
        ).fetchone()[0]
        conn.execute(
            "UPDATE repos SET status = 'indexing', ref = %s, error = NULL WHERE id = %s",
            (target_ref, repo_id),
        )

        stats = IndexStats()
        stats.commit_sha = checkout(url, target_ref, data_dir / "repos" / str(repo_id))
        files = collect_files(data_dir / "repos" / str(repo_id), max_file_bytes)
        stats.files_scanned = len(files)

        existing = {
            path: (file_id, sha)
            for file_id, path, sha in conn.execute(
                "SELECT id, path, sha256 FROM files WHERE repo_id = %s", (repo_id,)
            )
        }
        reembed_all = stored_model != embedder.name
        todo: list[SourceFile] = []
        for source in files:
            previous = existing.get(source.path)
            if previous is None:
                stats.files_added += 1
                todo.append(source)
            elif reembed_all or previous[1] != source.sha256:
                stats.files_changed += 1
                todo.append(source)
            else:
                stats.files_unchanged += 1

        for start in range(0, len(todo), _FILES_PER_BATCH):
            stats.chunks_embedded += _index_files(
                conn, repo_id, todo[start : start + _FILES_PER_BATCH], embedder
            )

        current_paths = {source.path for source in files}
        deleted = [fid for path, (fid, _) in existing.items() if path not in current_paths]
        if deleted:
            conn.execute("DELETE FROM files WHERE id = ANY(%s)", (deleted,))
        stats.files_deleted = len(deleted)
        stats.duration_ms = int((time.monotonic() - started) * 1000)

        with conn.transaction():
            conn.execute(
                "UPDATE repos SET status = 'ready', commit_sha = %s, embedding_model = %s,"
                " indexed_at = now(), error = NULL WHERE id = %s",
                (stats.commit_sha, embedder.name, repo_id),
            )
            conn.execute(
                "UPDATE index_runs SET status = 'succeeded', commit_sha = %s, files_scanned = %s,"
                " files_added = %s, files_changed = %s, files_deleted = %s, files_unchanged = %s,"
                " chunks_embedded = %s, duration_ms = %s, finished_at = now() WHERE id = %s",
                (
                    stats.commit_sha, stats.files_scanned, stats.files_added,
                    stats.files_changed, stats.files_deleted, stats.files_unchanged,
                    stats.chunks_embedded, stats.duration_ms, run_id,
                ),
            )
        log.info("indexed repo %s: %s", repo_id, stats.as_dict())
        return stats
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"[:2000]
        conn.execute(
            "UPDATE repos SET status = 'failed', error = %s WHERE id = %s", (message, repo_id)
        )
        if run_id is not None:
            conn.execute(
                "UPDATE index_runs SET status = 'failed', error = %s, duration_ms = %s,"
                " finished_at = now() WHERE id = %s",
                (message, int((time.monotonic() - started) * 1000), run_id),
            )
        raise
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s, %s)", (_LOCK_NAMESPACE, repo_id))


def _index_files(
    conn: psycopg.Connection, repo_id: int, files: list[SourceFile], embedder: Embedder
) -> int:
    """Chunk, embed and store a batch of files. Returns the number of chunks written."""
    prepared = [(source, chunk_file(source.path, source.text, source.language)) for source in files]
    texts = [embedding_text(source.path, chunk) for source, chunks in prepared for chunk in chunks]
    vectors = iter(embedder.embed_documents(texts) if texts else [])

    written = 0
    for source, chunks in prepared:
        with conn.transaction():
            file_id = conn.execute(
                "INSERT INTO files (repo_id, path, language, sha256, line_count, content)"
                " VALUES (%s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (repo_id, path) DO UPDATE SET language = EXCLUDED.language,"
                " sha256 = EXCLUDED.sha256, line_count = EXCLUDED.line_count,"
                " content = EXCLUDED.content, indexed_at = now()"
                " RETURNING id",
                (repo_id, source.path, source.language, source.sha256, source.line_count,
                 source.text),
            ).fetchone()[0]
            conn.execute("DELETE FROM chunks WHERE file_id = %s", (file_id,))
            rows = [
                (
                    repo_id, file_id, source.path, chunk.kind, chunk.symbol, chunk.start_line,
                    chunk.end_line, chunk.content, next(vectors),
                    head_text(source.path, chunk.symbol), expand_identifiers(chunk.content),
                )
                for chunk in chunks
            ]
            if rows:
                with conn.cursor() as cur:
                    cur.executemany(_INSERT_CHUNK, rows)
            written += len(rows)
    return written
