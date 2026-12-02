"""HTTP API. Interactive docs at /docs once the server is running."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID

import anthropic
import psycopg
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__, db, memory, store
from .agent import AgentError, answer_question
from .config import Settings, get_settings
from .embeddings import Embedder, FastEmbedEmbedder
from .indexer import IndexingInProgress, index_repo
from .repos import RepoError, normalize_repo_url, validate_ref
from .search import search
from .tools import ToolContext

log = logging.getLogger(__name__)


class RepoIn(BaseModel):
    url: str = Field(examples=["https://github.com/psf/requests"],
                     description="https URL or GitHub owner/name")
    ref: str | None = Field(None, description="Branch, tag or commit (default branch if omitted)")


class ReindexIn(BaseModel):
    ref: str | None = Field(None, description="Move to this ref; omit to re-fetch the current one")


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid"
    limit: int = Field(10, ge=1, le=50)


class ChatIn(BaseModel):
    repo_id: int
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = Field(None, description="Continue an earlier conversation")


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    llm_client: anthropic.Anthropic | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    shared: dict = {"embedder": embedder, "llm": llm_client}
    init_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with db.connect(settings.database_url, run_migrations=True) as conn:
            app.state.dimensions = db.embedding_dimensions(conn)
        app.state.pool = db.create_pool(settings.database_url)
        yield
        app.state.pool.close()

    app = FastAPI(
        title="Codebase RAG Assistant",
        version=__version__,
        description="Ask questions about a code repository and get answers with file:line "
        "citations. Retrieval is hybrid: pgvector similarity plus Postgres full-text search, "
        "merged with reciprocal rank fusion.",
        lifespan=lifespan,
    )

    def get_embedder() -> Embedder:
        with init_lock:
            if shared["embedder"] is None:
                shared["embedder"] = FastEmbedEmbedder(
                    settings.embedding_model,
                    cache_dir=str(settings.data_dir / "models"),
                    batch_size=settings.embedding_batch_size,
                )
            model = shared["embedder"]
        if model.dim != app.state.dimensions:
            raise HTTPException(
                500,
                f"{model.name} makes {model.dim}-dimensional vectors but the database stores "
                f"{app.state.dimensions}",
            )
        return model

    def get_llm() -> anthropic.Anthropic:
        with init_lock:
            if shared["llm"] is None:
                shared["llm"] = anthropic.Anthropic()
            return shared["llm"]

    def run_index(repo_id: int, ref: str | None) -> None:
        try:
            with app.state.pool.connection() as conn:
                index_repo(
                    conn, repo_id, get_embedder(), settings.data_dir, ref, settings.max_file_bytes
                )
        except IndexingInProgress:
            log.info("repository %s is already being indexed", repo_id)
        except Exception:  # the failure is recorded on the repos and index_runs rows
            log.exception("indexing repository %s failed", repo_id)

    def indexed_repo(conn: psycopg.Connection, repo_id: int) -> dict:
        repo = store.get_repo(conn, repo_id)
        if repo is None:
            raise HTTPException(404, "repository not found")
        if repo["commit_sha"] is None:  # a re-index in progress still serves the previous index
            raise HTTPException(409, f"repository is not indexed yet (status: {repo['status']})")
        return repo

    @app.get("/health")
    def health() -> dict:
        with app.state.pool.connection() as conn:
            conn.execute("SELECT 1")
        return {"status": "ok", "version": __version__}

    @app.post("/repos", status_code=202)
    def add_repo(body: RepoIn, background: BackgroundTasks) -> dict:
        """Register a repository and index it in the background. Poll GET /repos/{id}."""
        try:
            url, name = normalize_repo_url(body.url, allow_local=settings.allow_local_repos)
            validate_ref(body.ref or "")
        except RepoError as exc:
            raise HTTPException(422, str(exc)) from exc
        with app.state.pool.connection() as conn:
            existing = store.find_repo(conn, url)
            if existing and existing["status"] == "indexing":
                raise HTTPException(409, "repository is already being indexed")
            repo = store.upsert_repo(conn, url, name, body.ref)
        background.add_task(run_index, repo["id"], body.ref)
        return repo

    @app.get("/repos")
    def list_repos() -> list[dict]:
        with app.state.pool.connection() as conn:
            return store.list_repos(conn)

    @app.get("/repos/{repo_id}")
    def get_repo(repo_id: int) -> dict:
        with app.state.pool.connection() as conn:
            repo = store.get_repo(conn, repo_id)
            if repo is None:
                raise HTTPException(404, "repository not found")
            return {**repo, "index_runs": store.index_runs(conn, repo_id, limit=5)}

    @app.post("/repos/{repo_id}/reindex", status_code=202)
    def reindex(repo_id: int, body: ReindexIn, background: BackgroundTasks) -> dict:
        """Re-fetch the repository; only files whose content changed are re-embedded."""
        try:
            validate_ref(body.ref or "")
        except RepoError as exc:
            raise HTTPException(422, str(exc)) from exc
        with app.state.pool.connection() as conn:
            repo = store.get_repo(conn, repo_id)
        if repo is None:
            raise HTTPException(404, "repository not found")
        if repo["status"] == "indexing":
            raise HTTPException(409, "repository is already being indexed")
        background.add_task(run_index, repo_id, body.ref)
        return {"repo_id": repo_id, "status": "scheduled"}

    @app.post("/repos/{repo_id}/search")
    def search_repo(repo_id: int, body: SearchIn) -> dict:
        """Retrieval only (no LLM): the chunks the agent's search tool would see."""
        with app.state.pool.connection() as conn:
            indexed_repo(conn, repo_id)
            hits = search(
                conn, repo_id, body.query, get_embedder(), body.mode, body.limit,
                settings.search_candidates, settings.rrf_k,
            )
        return {
            "results": [
                {
                    "path": h.path, "start_line": h.start_line, "end_line": h.end_line,
                    "symbol": h.symbol, "kind": h.kind, "score": h.score, "ranks": h.ranks,
                    "content": h.content,
                }
                for h in hits
            ]
        }

    @app.post("/chat")
    def chat(body: ChatIn) -> dict:
        """Answer a question with Claude, citing file:line ranges it was shown."""
        with app.state.pool.connection() as conn:
            repo = indexed_repo(conn, body.repo_id)
            conversation_id, past = None, []
            if body.conversation_id is not None:
                conversation_id = str(body.conversation_id)
                owner = memory.conversation_repo(conn, conversation_id)
                if owner is None:
                    raise HTTPException(404, "conversation not found")
                if owner != body.repo_id:
                    raise HTTPException(422, "conversation belongs to another repository")
                past = memory.history(conn, conversation_id, settings.conversation_history_messages)

            tools = ToolContext(
                conn, body.repo_id, get_embedder(), settings.search_candidates, settings.rrf_k
            )
            try:
                result = answer_question(
                    get_llm(), tools, body.question,
                    repo_name=repo["name"], commit=repo["commit_sha"], history=past,
                    model=settings.llm_model, effort=settings.llm_effort,
                    max_tokens=settings.llm_max_tokens,
                    max_tool_rounds=settings.agent_max_tool_rounds,
                )
            except AgentError as exc:
                raise HTTPException(503, str(exc)) from exc

            if conversation_id is None:
                conversation_id = memory.start_conversation(conn, body.repo_id)
            memory.save_turn(conn, conversation_id, body.question, result)

        return {
            "conversation_id": conversation_id,
            "answer": result.answer,
            "citations": [c.as_dict() for c in result.citations],
            "tool_calls": result.tool_calls,
            "usage": result.usage,
            "model": result.model,
        }

    @app.get("/conversations/{conversation_id}")
    def get_conversation(conversation_id: UUID) -> dict:
        with app.state.pool.connection() as conn:
            if memory.conversation_repo(conn, str(conversation_id)) is None:
                raise HTTPException(404, "conversation not found")
            return {
                "conversation_id": str(conversation_id),
                "messages": memory.messages(conn, str(conversation_id)),
            }

    return app


app = create_app()
