# Codebase RAG Assistant

[![CI](https://github.com/ajatshatrusingh23/Codebase-RAG-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ajatshatrusingh23/Codebase-RAG-Assistant/actions/workflows/ci.yml)

Ask questions about a GitHub repository and get answers that cite `file:line` ranges.

- **Agent:** Claude uses tools to search and read the code.
- **Search:** hybrid retrieval combines pgvector similarity and PostgreSQL full-text search, merged with reciprocal rank fusion.
- **Index:** only files that changed are re-embedded.
- **Citations:** each one is checked against the lines the model was actually shown.

**Stack:** Python · FastAPI · Claude API (tool use) · PostgreSQL + pgvector · local ONNX embeddings (FastEmbed) · Docker · GitHub Actions

---

## Measured results

The scripts in this repo produced every number here. They ran on one laptop (Apple M4, 16 GB) with:

- PostgreSQL 17 and pgvector 0.8 in Docker;
- embeddings computed on the CPU by `BAAI/bge-small-en-v1.5`.

### Retrieval quality

The eval has 66 hand-labelled questions about [psf/requests](https://github.com/psf/requests) v2.32.3 ([dataset](evals/requests_v2.32.3.yaml), [report](evals/results/requests_v2.32.3.md)).

| Retriever | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| Vector (pgvector) | 63.6% | 92.4% | 95.5% | 0.746 |
| Keyword (Postgres full-text) | 39.4% | 75.8% | 86.4% | 0.544 |
| **Hybrid (RRF)** | 57.6% | **92.4%** | 95.5% | 0.722 |

| Recall@5 by question type | Concept questions (n=55) | Questions naming an identifier (n=11) |
|---|---|---|
| Vector | 92.7% | 90.9% |
| Keyword | 70.9% | 100.0% |
| Hybrid | 90.9% | **100.0%** |

What the eval shows:

- **Against keyword-only:** hybrid search beat it by 16.7 points of Recall@5 (paired bootstrap 95% CI: +7.6 to +27.3).
- **Against vector-only:** hybrid tied it at 92.4% (CI for the difference: −6.1 to +6.1). Hybrid found all 11 questions that name an identifier; vector search found 10.
- **At rank 1:** hybrid did slightly worse than vector-only (57.6% vs 63.6%). RRF favours chunks that both retrievers rank moderately well, often tests and docs. It ranks those above an implementation that only vector search puts first.
- **No tuning:** these are first-run numbers. The settings (RRF k = 60, 50 candidates per retriever, BM25-weighted keywords) were fixed before the eval ran.

**What counts as relevant:** the code that implements the answer. Docs and tests that discuss it count as misses. To reproduce, run `codebase-rag eval evals/requests_v2.32.3.yaml`, or run the *Retrieval eval* workflow from the Actions tab.

### Incremental indexing (psf/requests)

| Run | Files changed | Chunks embedded | Time |
|---|---|---|---|
| Full index at v2.32.2 | 90 new | 1,012 | 172.8 s |
| Re-index to v2.32.3 | 3 of 90 | 73 | 17.5 s |
| Re-index with nothing changed | 0 | 0 | 5.5 s |

CPU embedding dominates the time. Each re-index includes the shallow `git fetch` and hashing every file.

### Tests

There are 27 tests:

- unit tests for chunking, ranking, citation checks and eval scoring;
- integration tests against PostgreSQL with pgvector, covering incremental re-indexing, all three retrievers and the HTTP API;
- tests of the agent loop against a scripted fake of the Claude Messages API.

CI runs lint, the tests and a Docker build on every push to `main` and on every pull request.

---

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        G[shallow git fetch] --> F[tracked text files]
        F --> H{sha256 changed?}
        H -- no --> K[keep chunks and vectors]
        H -- yes --> C[chunk: Python AST / headings / blocks]
        C --> E[embed locally, 384-d]
        E --> DB[(PostgreSQL<br/>pgvector + tsvector)]
    end
    subgraph Answering
        Q[question] --> A[Claude tool-use loop]
        A -- search_code --> R[vector + keyword, fused with RRF]
        R --> DB
        A -- read_file / find_symbol / list_files --> DB
        A --> V[check every file:line citation]
        V --> O[answer + verified citations]
    end
```

### Indexing (`indexer.py`, `chunking.py`, `repos.py`)

- **Fetching:** a shallow fetch of the branch, tag or commit goes into a working copy that's kept between runs.
- **File selection:** tracked text files only. Binaries, symlinks, lockfiles, vendored directories and files over 400 KB are skipped.
- **Chunking:**
  - Python is split with the `ast` module into functions, methods, class bodies and module-level code. A decorator or a comment directly above a definition stays with it.
  - Markdown and reStructuredText are split by heading.
  - Other languages are split at top-level definitions.
  - Chunks over 60 lines become 50-line windows that overlap by 10 lines.
  - Every chunk keeps its exact line numbers.
- **What gets stored per chunk:**
  - a 384-dimensional embedding of the path, symbol name and code;
  - a `tsvector` that weights path and symbol words highest (weight A), then the code (weight B). In the code, compound identifiers are split, so `getUserName` also matches "user name".
- **Incremental updates:**
  - Each file's SHA-256 is stored, so unchanged files are skipped.
  - Changed files are re-chunked and re-embedded, one transaction per file, so an interrupted run leaves a consistent index.
  - Deleted files cascade away their chunks.
  - Changing the embedding model re-embeds everything.
  - A Postgres advisory lock stops two runs from indexing the same repository at once.

### Retrieval (`search.py`)

- **Vector:** cosine distance over an HNSW index, using pgvector's iterative scan so that filtering by repository doesn't starve the results.
- **Keyword:** Postgres full-text search, with each question term weighted by its BM25 IDF across the repository's chunks. A match in the path or symbol name counts twice. Postgres' `ts_rank` has no IDF, so a word found in every chunk (such as "request" in an HTTP library) would otherwise count as much as a rare, telling one.
- **Hybrid:** reciprocal rank fusion of the top 50 from each list, `score = Σ 1 / (60 + rank)`. It needs no score normalisation across retrievers.

### Agent (`agent.py`, `tools.py`, `citations.py`, `memory.py`)

- **Model and tools:** Claude (`claude-opus-5-5` by default) has four tools: `search_code`, `read_file`, `find_symbol` and `list_files`. Every tool returns numbered lines.
- **Tool-use loop:** the loop is written explicitly rather than using the SDK's tool runner. After 8 tool rounds, the next request sets `tool_choice: none`, so Claude must answer from what it has seen.
- **History:** within one question it is append-only: each response, thinking blocks included, is sent back unchanged.
- **Prompt caching:** caching covers the growing prefix across rounds.
- **Refusals:** the server-side refusal fallback is enabled (`fallbacks: "default"`).
- **Citation checks:** every `path:start-end` in the answer is checked. A citation is *verified* only if the file is indexed, the lines exist, and a tool showed every cited line to the model during this answer.
- **Conversation memory:** questions and answers are stored in Postgres and replayed as text for follow-up questions (the last 10 messages).

### Database schema (`migrations/001_init.sql`)

| Table | Holds |
|---|---|
| `repos` | URL, tracked ref, indexed commit, embedding model, status |
| `files` | path, language, SHA-256, line count, content snapshot (served by `read_file`) |
| `chunks` | kind, symbol, line range, code, `vector(384)` (HNSW index), `tsvector` (GIN index) |
| `index_runs` | per-run stats: files added / changed / deleted / unchanged, chunks embedded, duration |
| `conversations` | one row per conversation |
| `messages` | questions, answers, checked citations, tool trace, token usage |
| `eval_runs` | retriever, k, Recall@k, MRR, config |
| `eval_results` | rank of the first relevant chunk and the retrieved chunks, per question |

---

## Quick start

### Docker Compose

```bash
cp .env.example .env          # set ANTHROPIC_API_KEY (only needed for /chat)
docker compose up --build     # API on http://localhost:8000, docs at /docs
```

```bash
# Index a repository (runs in the background; poll GET /repos/1 until status is "ready")
curl -X POST localhost:8000/repos -H 'content-type: application/json' \
     -d '{"url": "https://github.com/psf/requests", "ref": "v2.32.3"}'

# Retrieval only, no LLM
curl -X POST localhost:8000/repos/1/search -H 'content-type: application/json' \
     -d '{"query": "where is the redirect limit enforced", "mode": "hybrid"}'

# Ask Claude; pass the returned conversation_id to ask a follow-up
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"repo_id": 1, "question": "How does requests decide to drop the Authorization header on a redirect?"}'
```

### Local development

```bash
docker compose up -d db                      # PostgreSQL 17 + pgvector on port 5433
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

codebase-rag index psf/requests --ref v2.32.3
codebase-rag search psf/requests "how are cookies sent" --show-code
codebase-rag ask psf/requests "How are redirects limited?"   # needs ANTHROPIC_API_KEY
codebase-rag eval evals/requests_v2.32.3.yaml
codebase-rag serve                           # http://127.0.0.1:8000/docs

ruff check . && pytest -q                    # tests use the rag_test database
```

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/repos` | Register a repository (`url`, optional `ref`) and index it in the background |
| `GET` | `/repos` | List repositories with file and chunk counts |
| `GET` | `/repos/{id}` | Status and the last five indexing runs |
| `POST` | `/repos/{id}/reindex` | Re-fetch (optionally a new `ref`) and re-embed only changed files |
| `POST` | `/repos/{id}/search` | Hybrid, vector or keyword retrieval, with each retriever's rank |
| `POST` | `/chat` | Answer a question: `answer`, `citations` (each with `verified`), `tool_calls`, `usage`, `conversation_id` |
| `GET` | `/conversations/{id}` | A conversation's messages |
| `GET` | `/health` | Liveness and database check |

## Configuration

Settings come from environment variables or `.env`; see [`.env.example`](.env.example).

| Variable | Default | |
|---|---|---|
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5433/rag` | |
| `ANTHROPIC_API_KEY` | none | Needed only for `/chat` and `codebase-rag ask` |
| `LLM_MODEL` / `LLM_EFFORT` | `claude-opus-5-5` / `high` | |
| `AGENT_MAX_TOOL_ROUNDS` | `8` | |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Must produce 384-dimensional vectors |
| `SEARCH_CANDIDATES` / `RRF_K` | `50` / `60` | |
| `DATA_DIR` | `data` | Cloned repositories and the model cache |

## Limitations

- **Evaluation scope:** the eval covers one Python repository, so its numbers say nothing yet about other languages or repository sizes.
- **Chunking:** only Python is chunked with a real parser. Other languages use line heuristics.
- **Keyword ranking:** only IDF weighting comes from BM25. Term frequency and length normalisation are left to `ts_rank_cd`, which only breaks ties.
- **Embedding speed:** embeddings run on the CPU, so a first index of a large repository is slow (about 6 chunks per second here).
- **Background jobs:** indexing runs as an in-process background task. If the process stops mid-run, the run stays marked `running`.
- **Repository access:** only public repositories over `https://` are supported.

## Project layout

```
src/codebase_rag/
  api.py          FastAPI app
  cli.py          codebase-rag command
  agent.py        Claude tool-use loop
  tools.py        search_code, read_file, find_symbol, list_files
  citations.py    file:line extraction and verification
  memory.py       conversations
  search.py       vector, keyword (BM25-weighted) and hybrid (RRF) retrieval
  indexer.py      incremental indexing
  chunking.py     AST / heading / block chunking
  repos.py        git fetch and file discovery
  embeddings.py   local ONNX embeddings (and a hashing embedder for tests)
  evals.py        Recall@k, MRR, paired bootstrap
  migrations/     SQL schema
evals/            labelled questions and the measured report
tests/            unit and integration tests
```

## License

MIT
