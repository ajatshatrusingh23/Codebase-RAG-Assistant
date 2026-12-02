"""PostgreSQL connections and schema migrations."""

from __future__ import annotations

from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

# Key for the advisory lock that stops two processes migrating at the same time.
_MIGRATION_LOCK = 72_310_001


def migrate(conn: psycopg.Connection) -> list[str]:
    """Apply the migrations in codebase_rag/migrations that have not run yet; return their names."""
    conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK,))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            " version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())"
        )
        applied = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
        files = sorted(
            (f for f in resources.files("codebase_rag").joinpath("migrations").iterdir()
             if f.name.endswith(".sql")),
            key=lambda f: f.name,
        )
        newly_applied = []
        for migration in files:
            if migration.name in applied:
                continue
            with conn.transaction():
                conn.execute(migration.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)", (migration.name,)
                )
            newly_applied.append(migration.name)
        return newly_applied
    finally:
        conn.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_LOCK,))


def connect(database_url: str, run_migrations: bool = False) -> psycopg.Connection:
    """Open an autocommit connection with the pgvector type registered.

    The vector type only exists once the first migration has run, so pass
    run_migrations=True (or call migrate() beforehand) on a fresh database.
    """
    conn = psycopg.connect(database_url, autocommit=True)
    if run_migrations:
        migrate(conn)
    register_vector(conn)
    return conn


def embedding_dimensions(conn: psycopg.Connection) -> int:
    """Dimensions of chunks.embedding, as declared in the schema."""
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute"
        " WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()
    return int(row[0])


def create_pool(database_url: str, max_size: int = 10) -> ConnectionPool:
    def configure(conn: psycopg.Connection) -> None:
        conn.autocommit = True
        register_vector(conn)

    return ConnectionPool(
        database_url, min_size=1, max_size=max_size, configure=configure, open=True
    )
