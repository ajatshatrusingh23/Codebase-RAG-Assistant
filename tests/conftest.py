from __future__ import annotations

import os
import subprocess
from pathlib import Path

import psycopg
import pytest

from codebase_rag import db
from codebase_rag.config import Settings
from codebase_rag.embeddings import HashEmbedder

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag_test"
)

MODELS_PY = '''"""Order models."""
import json

TAX_RATE = 0.18


class Order:
    """A customer order."""

    currency = "INR"

    def __init__(self, items):
        self.items = items

    def total(self):
        """Sum of item prices including tax."""
        subtotal = sum(price for _, price in self.items)
        return round(subtotal * (1 + TAX_RATE), 2)

    # Serialise for the API layer.
    @property
    def as_json(self):
        return json.dumps({"items": self.items, "total": self.total()})


def apply_discount(order, percent):
    """Reduce every item price by a percentage."""
    order.items = [(name, price * (1 - percent / 100)) for name, price in order.items]
    return order
'''

PAYMENTS_JS = """export function chargeCard(card, amount) {
  if (amount <= 0) {
    throw new Error("amount must be positive");
  }
  return gateway.charge(card.token, amount);
}

export const refundPayment = async (paymentId) => {
  return gateway.refund(paymentId);
};
"""

README_MD = """# Shop

A small example shop.

## Payments

Cards are charged through the payment gateway.

## Orders

Orders include 18% tax.
"""


def git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        cwd=cwd, check=True, capture_output=True,
    )


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """A small git repository: Python, JavaScript and Markdown files."""
    root = tmp_path / "shop"
    (root / "app").mkdir(parents=True)
    (root / "app" / "models.py").write_text(MODELS_PY)
    (root / "app" / "payments.js").write_text(PAYMENTS_JS)
    (root / "README.md").write_text(README_MD)
    git("init", "--quiet", "--initial-branch=main", cwd=root)
    git("add", ".", cwd=root)
    git("commit", "--quiet", "-m", "initial", cwd=root)
    return root


@pytest.fixture(scope="session")
def database_url() -> str:
    if not TEST_DATABASE_URL.rsplit("/", 1)[-1].endswith("_test"):
        pytest.exit("TEST_DATABASE_URL must point at a database whose name ends in _test")
    try:
        with psycopg.connect(TEST_DATABASE_URL, autocommit=True, connect_timeout=3) as conn:
            # Start every test session from an empty schema.
            conn.execute("DROP SCHEMA public CASCADE")
            conn.execute("CREATE SCHEMA public")
            db.migrate(conn)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL with pgvector is not reachable ({exc})")
    return TEST_DATABASE_URL


@pytest.fixture
def conn(database_url: str):
    connection = db.connect(database_url)
    connection.execute("TRUNCATE repos, conversations, eval_runs RESTART IDENTITY CASCADE")
    yield connection
    connection.close()


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(384)


@pytest.fixture
def settings(database_url: str, tmp_path: Path) -> Settings:
    return Settings(
        database_url=database_url, data_dir=tmp_path / "data", allow_local_repos=True
    )
