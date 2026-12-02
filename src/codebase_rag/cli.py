"""Command-line interface: index repositories, search them, ask questions, run evals."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path

from . import db, store
from .config import Settings, get_settings
from .embeddings import FastEmbedEmbedder
from .indexer import index_repo
from .repos import normalize_repo_url
from .search import search


def _embedder(settings: Settings) -> FastEmbedEmbedder:
    return FastEmbedEmbedder(
        settings.embedding_model,
        cache_dir=str(settings.data_dir / "models"),
        batch_size=settings.embedding_batch_size,
    )


def _connect(settings: Settings):
    return db.connect(settings.database_url, run_migrations=True)


def _require_repo(conn, key: str) -> dict:
    repo = store.find_repo(conn, key)
    if repo is None:
        sys.exit(f"unknown repository {key!r}; index it first with: codebase-rag index <url>")
    return repo


def cmd_index(args: argparse.Namespace, settings: Settings) -> None:
    conn = _connect(settings)
    url, name = normalize_repo_url(args.url, allow_local=settings.allow_local_repos)
    repo = store.upsert_repo(conn, url, name, args.ref)
    stats = index_repo(
        conn, repo["id"], _embedder(settings), settings.data_dir, args.ref,
        settings.max_file_bytes,
    )
    print(json.dumps({"repo_id": repo["id"], "name": name, **stats.as_dict()}, indent=2))


def cmd_repos(args: argparse.Namespace, settings: Settings) -> None:
    conn = _connect(settings)
    for repo in store.list_repos(conn):
        commit = (repo["commit_sha"] or "")[:10]
        print(f"{repo['id']:>3}  {repo['name']:<40} {repo['status']:<9} {commit:<10}"
              f" {repo['files']:>6} files {repo['chunks']:>7} chunks")


def cmd_search(args: argparse.Namespace, settings: Settings) -> None:
    conn = _connect(settings)
    repo = _require_repo(conn, args.repo)
    hits = search(
        conn, repo["id"], args.query, _embedder(settings), args.mode, args.limit,
        settings.search_candidates, settings.rrf_k,
    )
    for number, hit in enumerate(hits, start=1):
        ranks = " ".join(f"{name}#{rank}" for name, rank in sorted(hit.ranks.items()))
        print(f"{number:>2}. {hit.location}  {hit.symbol or ''}  [{ranks}]")
        if args.show_code:
            print(textwrap.indent(hit.content[:600], "      "))


def cmd_ask(args: argparse.Namespace, settings: Settings) -> None:
    import anthropic

    from . import memory
    from .agent import AgentError, answer_question
    from .tools import ToolContext

    conn = _connect(settings)
    repo = _require_repo(conn, args.repo)
    if repo["commit_sha"] is None:
        sys.exit(f"{repo['name']} is not indexed yet (status: {repo['status']})")
    past = []
    if args.conversation:
        past = memory.history(conn, args.conversation, settings.conversation_history_messages)
    tools = ToolContext(
        conn, repo["id"], _embedder(settings), settings.search_candidates, settings.rrf_k
    )
    try:
        result = answer_question(
            anthropic.Anthropic(), tools, args.question,
            repo_name=repo["name"], commit=repo["commit_sha"], history=past,
            model=settings.llm_model, effort=settings.llm_effort,
            max_tokens=settings.llm_max_tokens, max_tool_rounds=settings.agent_max_tool_rounds,
        )
    except AgentError as exc:
        sys.exit(str(exc))
    conversation = args.conversation or memory.start_conversation(conn, repo["id"])
    memory.save_turn(conn, conversation, args.question, result)

    print(result.answer)
    if result.citations:
        print("\nCitations:")
        for c in result.citations:
            mark = "ok " if c.verified else ("not shown to the model" if c.exists else "not found")
            print(f"  [{mark.strip()}] {c.path}:{c.start_line}-{c.end_line}")
    tools_used = ", ".join(call["tool"] for call in result.tool_calls) or "none"
    print(f"\nTools used: {tools_used}")
    print(f"Tokens: {result.usage}  |  conversation: {conversation}")


def cmd_serve(args: argparse.Namespace, settings: Settings) -> None:
    import uvicorn

    uvicorn.run("codebase_rag.api:app", host=args.host, port=args.port)


def cmd_eval(args: argparse.Namespace, settings: Settings) -> None:
    from .evals import run_eval

    conn = _connect(settings)
    report = run_eval(
        conn, _embedder(settings), Path(args.dataset), settings.data_dir, args.k,
        settings.search_candidates, settings.rrf_k,
    )
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="codebase-rag", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", help="index (or incrementally re-index) a repository")
    p.add_argument("url", help="https URL or GitHub owner/name")
    p.add_argument("--ref", help="branch, tag or commit (default: the default branch)")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("repos", help="list indexed repositories")
    p.set_defaults(func=cmd_repos)

    p = sub.add_parser("search", help="search a repository without the LLM")
    p.add_argument("repo", help="repository id, URL or owner/name")
    p.add_argument("query")
    p.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--show-code", action="store_true")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="ask Claude a question about a repository (needs an API key)")
    p.add_argument("repo", help="repository id, URL or owner/name")
    p.add_argument("question")
    p.add_argument("--conversation", help="conversation id to continue")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval", help="measure retrieval quality on a labelled dataset")
    p.add_argument("dataset", help="path to a dataset YAML file, e.g. evals/requests_v2.32.3.yaml")
    p.add_argument("--k", type=int, default=5, help="cutoff for the headline recall (default 5)")
    p.add_argument("--out", help="also write the markdown report to this file")
    p.set_defaults(func=cmd_eval)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    args.func(args, get_settings())


if __name__ == "__main__":
    main()
