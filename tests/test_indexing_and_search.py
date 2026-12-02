import pytest

from codebase_rag import store
from codebase_rag.embeddings import HashEmbedder
from codebase_rag.indexer import index_repo
from codebase_rag.search import search

from .conftest import MODELS_PY, git

pytestmark = pytest.mark.db


class CountingEmbedder(HashEmbedder):
    """Counts how many texts were embedded, to prove unchanged files are skipped."""

    def __init__(self, name: str = "hash-384"):
        super().__init__(384)
        self.name = name
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


def _register(conn, path) -> int:
    return store.upsert_repo(conn, str(path), path.name, None)["id"]


def test_full_index_then_search_every_mode(conn, sample_repo, tmp_path, embedder):
    repo_id = _register(conn, sample_repo)
    stats = index_repo(conn, repo_id, embedder, tmp_path / "data")

    assert stats.files_scanned == stats.files_added == 3
    repo = store.get_repo(conn, repo_id)
    assert repo["status"] == "ready" and repo["commit_sha"] == stats.commit_sha
    assert repo["embedding_model"] == embedder.name

    for mode in ("vector", "keyword", "hybrid"):
        hits = search(conn, repo_id, "how is tax added to the order total", embedder, mode, 3)
        assert hits, mode
        assert any(h.symbol == "Order.total" for h in hits), mode

    hybrid = search(conn, repo_id, "apply_discount percentage", embedder, "hybrid", 1)[0]
    assert hybrid.symbol == "apply_discount"
    assert set(hybrid.ranks) <= {"vector", "keyword"} and hybrid.ranks


def test_reindex_only_embeds_new_and_changed_files(conn, sample_repo, tmp_path):
    repo_id = _register(conn, sample_repo)
    data = tmp_path / "data"
    first = CountingEmbedder()
    index_repo(conn, repo_id, first, data)
    total_chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    assert first.embedded == total_chunks

    # Change one file, add one, delete one, leave README.md alone.
    (sample_repo / "app" / "models.py").write_text(MODELS_PY.replace("0.18", "0.05"))
    (sample_repo / "app" / "shipping.py").write_text("def ship(order):\n    return order\n")
    (sample_repo / "app" / "payments.js").unlink()
    git("add", "-A", cwd=sample_repo)
    git("commit", "--quiet", "-m", "update", cwd=sample_repo)

    second = CountingEmbedder()
    stats = index_repo(conn, repo_id, second, data)
    assert (stats.files_changed, stats.files_added, stats.files_deleted, stats.files_unchanged) == (
        1, 1, 1, 1
    )
    changed_chunks = conn.execute(
        "SELECT count(*) FROM chunks WHERE path IN ('app/models.py', 'app/shipping.py')"
    ).fetchone()[0]
    assert second.embedded == stats.chunks_embedded == changed_chunks
    assert not conn.execute("SELECT 1 FROM files WHERE path = 'app/payments.js'").fetchone()
    content = conn.execute("SELECT content FROM files WHERE path = 'app/models.py'").fetchone()[0]
    assert "0.05" in content

    # Nothing changed: nothing is embedded.
    third = CountingEmbedder()
    assert index_repo(conn, repo_id, third, data).chunks_embedded == 0
    assert third.embedded == 0

    # A different embedding model invalidates every stored vector.
    fourth = CountingEmbedder(name="another-model")
    stats = index_repo(conn, repo_id, fourth, data)
    assert stats.files_changed == stats.files_scanned
    assert fourth.embedded == conn.execute("SELECT count(*) FROM chunks").fetchone()[0]

    runs = store.index_runs(conn, repo_id)
    assert [r["status"] for r in runs] == ["succeeded"] * 4


def test_failed_index_is_recorded(conn, tmp_path, embedder):
    repo = store.upsert_repo(conn, str(tmp_path / "missing"), "missing", None)
    with pytest.raises(Exception, match="git"):
        index_repo(conn, repo["id"], embedder, tmp_path / "data")
    assert store.get_repo(conn, repo["id"])["status"] == "failed"
    assert store.index_runs(conn, repo["id"])[0]["status"] == "failed"
