"""Conversation memory: questions and answers stored in Postgres, replayed as text.

Only the user's questions and the final answers are replayed into the next request; the
earlier tool calls and thinking are not. That keeps follow-up questions cheap and never
edits a transcript that still carries thinking blocks.
"""

from __future__ import annotations

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .agent import AgentResult


def start_conversation(conn: psycopg.Connection, repo_id: int) -> str:
    row = conn.execute(
        "INSERT INTO conversations (repo_id) VALUES (%s) RETURNING id", (repo_id,)
    ).fetchone()
    return str(row[0])


def conversation_repo(conn: psycopg.Connection, conversation_id: str) -> int | None:
    row = conn.execute(
        "SELECT repo_id FROM conversations WHERE id = %s", (conversation_id,)
    ).fetchone()
    return row[0] if row else None


def history(conn: psycopg.Connection, conversation_id: str, limit: int) -> list[dict[str, str]]:
    """The last `limit` messages, oldest first, starting with a user turn."""
    rows = conn.execute(
        "SELECT role, content FROM (SELECT id, role, content FROM messages"
        " WHERE conversation_id = %s ORDER BY id DESC LIMIT %s) recent ORDER BY id",
        (conversation_id, limit),
    ).fetchall()
    turns = [{"role": role, "content": content} for role, content in rows]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return turns


def save_turn(
    conn: psycopg.Connection, conversation_id: str, question: str, result: AgentResult
) -> None:
    with conn.transaction():
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s)",
            (conversation_id, question),
        )
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, citations, tool_calls, usage)"
            " VALUES (%s, 'assistant', %s, %s, %s, %s)",
            (
                conversation_id, result.answer,
                Jsonb([c.as_dict() for c in result.citations]),
                Jsonb(result.tool_calls), Jsonb(result.usage),
            ),
        )


def messages(conn: psycopg.Connection, conversation_id: str) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(
            "SELECT role, content, citations, tool_calls, usage, created_at FROM messages"
            " WHERE conversation_id = %s ORDER BY id",
            (conversation_id,),
        ).fetchall()
