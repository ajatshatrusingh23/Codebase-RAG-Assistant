-- Codebase RAG Assistant schema: repositories, files and chunks (embeddings + full-text),
-- indexing runs, conversation memory, and retrieval evaluation runs.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE repos (
    id              BIGSERIAL PRIMARY KEY,
    url             TEXT        NOT NULL UNIQUE,
    name            TEXT        NOT NULL,                      -- owner/name, for display
    ref             TEXT        NOT NULL DEFAULT '',           -- branch, tag or commit; '' = default branch
    status          TEXT        NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'indexing', 'ready', 'failed')),
    commit_sha      TEXT,                                      -- commit the current index was built from
    embedding_model TEXT,                                      -- model that produced the stored vectors
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    indexed_at      TIMESTAMPTZ
);

CREATE TABLE files (
    id          BIGSERIAL PRIMARY KEY,
    repo_id     BIGINT      NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    path        TEXT        NOT NULL,
    language    TEXT        NOT NULL,
    sha256      TEXT        NOT NULL,       -- content hash: unchanged files are never re-embedded
    line_count  INTEGER     NOT NULL,
    content     TEXT        NOT NULL,       -- snapshot served by the read_file tool and citation checks
    indexed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (repo_id, path)
);

CREATE TABLE chunks (
    id          BIGSERIAL PRIMARY KEY,
    repo_id     BIGINT      NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    file_id     BIGINT      NOT NULL REFERENCES files (id) ON DELETE CASCADE,
    path        TEXT        NOT NULL,
    kind        TEXT        NOT NULL,       -- function | method | class | module | section | block
    symbol      TEXT,
    start_line  INTEGER     NOT NULL,
    end_line    INTEGER     NOT NULL,
    content     TEXT        NOT NULL,
    embedding   vector(384) NOT NULL,
    tsv         tsvector    NOT NULL,       -- path/symbol words weighted A, code words weighted B
    CHECK (start_line >= 1 AND end_line >= start_line)
);

CREATE INDEX chunks_repo_idx      ON chunks (repo_id);
CREATE INDEX chunks_file_idx      ON chunks (file_id);
CREATE INDEX chunks_tsv_idx       ON chunks USING gin (tsv);
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE index_runs (
    id               BIGSERIAL PRIMARY KEY,
    repo_id          BIGINT      NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    status           TEXT        NOT NULL DEFAULT 'running'
                     CHECK (status IN ('running', 'succeeded', 'failed')),
    ref              TEXT        NOT NULL DEFAULT '',
    commit_sha       TEXT,
    files_scanned    INTEGER     NOT NULL DEFAULT 0,
    files_added      INTEGER     NOT NULL DEFAULT 0,
    files_changed    INTEGER     NOT NULL DEFAULT 0,
    files_deleted    INTEGER     NOT NULL DEFAULT 0,
    files_unchanged  INTEGER     NOT NULL DEFAULT 0,
    chunks_embedded  INTEGER     NOT NULL DEFAULT 0,
    duration_ms      INTEGER,
    error            TEXT,
    started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at      TIMESTAMPTZ
);

CREATE INDEX index_runs_repo_idx ON index_runs (repo_id, id DESC);

CREATE TABLE conversations (
    id          UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    repo_id     BIGINT      NOT NULL REFERENCES repos (id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE messages (
    id               BIGSERIAL PRIMARY KEY,
    conversation_id  UUID        NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role             TEXT        NOT NULL CHECK (role IN ('user', 'assistant')),
    content          TEXT        NOT NULL,
    citations        JSONB       NOT NULL DEFAULT '[]',
    tool_calls       JSONB       NOT NULL DEFAULT '[]',     -- the agent's tool trace for this answer
    usage            JSONB,                                 -- token usage summed over the agent loop
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX messages_conversation_idx ON messages (conversation_id, id);

CREATE TABLE eval_runs (
    id           BIGSERIAL PRIMARY KEY,
    dataset      TEXT             NOT NULL,
    repo_id      BIGINT           REFERENCES repos (id) ON DELETE SET NULL,
    commit_sha   TEXT,
    retriever    TEXT             NOT NULL CHECK (retriever IN ('vector', 'keyword', 'hybrid')),
    k            INTEGER          NOT NULL,
    questions    INTEGER          NOT NULL,
    recall_at_k  DOUBLE PRECISION NOT NULL,
    mrr          DOUBLE PRECISION NOT NULL,                 -- mean reciprocal rank within the top 10
    config       JSONB            NOT NULL DEFAULT '{}',
    created_at   TIMESTAMPTZ      NOT NULL DEFAULT now()
);

CREATE TABLE eval_results (
    run_id       BIGINT  NOT NULL REFERENCES eval_runs (id) ON DELETE CASCADE,
    question_id  TEXT    NOT NULL,
    category     TEXT,
    hit_rank     INTEGER,                                   -- rank of the first relevant chunk; NULL = not in top 10
    retrieved    JSONB   NOT NULL,                          -- [{path, start_line, end_line}] in rank order
    PRIMARY KEY (run_id, question_id)
);
