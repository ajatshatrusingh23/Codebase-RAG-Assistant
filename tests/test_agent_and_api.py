"""The agent and the HTTP API, with the Claude API replaced by a scripted fake at the HTTP layer
(the real SDK still builds the requests and parses the responses)."""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from codebase_rag import store
from codebase_rag.agent import FALLBACK_BETA, FINAL_ROUND_NOTE, answer_question
from codebase_rag.api import create_app
from codebase_rag.indexer import index_repo
from codebase_rag.tools import ToolContext

pytestmark = pytest.mark.db


def tool_use(tool_id: str, name: str, arguments: dict, thinking: bool = False) -> dict:
    content = []
    if thinking:
        content.append({"type": "thinking", "thinking": "", "signature": "sig-" + tool_id})
    content.append({"type": "tool_use", "id": tool_id, "name": name, "input": arguments})
    return {"content": content, "stop_reason": "tool_use"}


def text(answer: str) -> dict:
    return {"content": [{"type": "text", "text": answer}], "stop_reason": "end_turn"}


def fake_claude(script: list[dict]) -> tuple[anthropic.Anthropic, list[dict]]:
    """An Anthropic client whose HTTP transport replays `script`, recording each request."""
    requests: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append({"body": json.loads(request.content),
                         "beta": request.headers.get("anthropic-beta")})
        step = script[len(requests) - 1]
        return httpx2.Response(200, json={
            "id": f"msg_{len(requests)}", "type": "message", "role": "assistant",
            "model": "claude-opus-5-5", "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20,
                      "cache_read_input_tokens": 50, "cache_creation_input_tokens": 0},
            **step,
        })

    client = anthropic.Anthropic(
        api_key="test-key", base_url="http://claude.test", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return client, requests


@pytest.fixture
def indexed(conn, sample_repo, tmp_path, embedder) -> int:
    repo_id = store.upsert_repo(conn, str(sample_repo), "shop", None)["id"]
    index_repo(conn, repo_id, embedder, tmp_path / "data")
    return repo_id


def _ask(client, conn, repo_id, embedder, question, **kwargs):
    tools = ToolContext(conn, repo_id, embedder)
    return answer_question(client, tools, question, repo_name="shop", commit="abc123", **kwargs)


def test_agent_runs_tools_and_verifies_citations(conn, indexed, embedder):
    client, requests = fake_claude([
        tool_use("toolu_1", "search_code", {"query": "order total tax"}, thinking=True),
        tool_use("toolu_2", "read_file", {"path": "app/models.py", "start_line": 15,
                                          "end_line": 18}),
        text("Tax is applied in `app/models.py:15-18`. Lines app/models.py:24-25 are blank."),
    ])
    result = _ask(client, conn, indexed, embedder, "Where is tax applied?")

    assert [call["tool"] for call in result.tool_calls] == ["search_code", "read_file"]
    assert result.stop_reason == "end_turn"
    assert result.usage["input_tokens"] == 300 and result.usage["cache_read_input_tokens"] == 150
    verified = {(c.path, c.start_line, c.end_line): c.verified for c in result.citations}
    assert verified == {("app/models.py", 15, 18): True, ("app/models.py", 24, 25): False}

    first, second, third = (r["body"] for r in requests)
    assert all(r["beta"] == FALLBACK_BETA for r in requests)
    assert first["fallbacks"] == "default" and first["tool_choice"] == {"type": "auto"}
    assert first["output_config"] == {"effort": "high"}
    assert {t["name"] for t in first["tools"]} == {
        "search_code", "read_file", "find_symbol", "list_files"
    }
    # History is append-only: the assistant turn (thinking block included) goes back as is,
    # followed by the tool results in a single user message.
    assistant, results = second["messages"][-2:]
    assert [b["type"] for b in assistant["content"]] == ["thinking", "tool_use"]
    assert assistant["content"][0]["signature"] == "sig-toolu_1"
    assert results["content"][0]["tool_use_id"] == "toolu_1"
    assert results["content"][0]["content"].startswith("[1] ")
    assert third["messages"][-1]["content"][0]["content"].startswith("app/models.py (lines 15-18")


def test_agent_stops_calling_tools_after_the_round_limit(conn, indexed, embedder):
    client, requests = fake_claude([
        tool_use("toolu_1", "list_files", {"prefix": "app/"}),
        text("app/models.py and app/payments.js."),
    ])
    result = _ask(client, conn, indexed, embedder, "What files are there?", max_tool_rounds=1)
    final_request = requests[-1]["body"]
    assert final_request["tool_choice"] == {"type": "none"}
    assert final_request["messages"][-1]["content"][-1] == {"type": "text",
                                                            "text": FINAL_ROUND_NOTE}
    assert result.answer == "app/models.py and app/payments.js."


def test_agent_reports_tool_errors_to_the_model(conn, indexed, embedder):
    client, requests = fake_claude([
        tool_use("toolu_1", "read_file", {"path": "models.py", "start_line": 1, "end_line": 5}),
        text("Done."),
    ])
    _ask(client, conn, indexed, embedder, "Show models.py")
    tool_result = requests[1]["body"]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True
    assert "Did you mean: app/models.py" in tool_result["content"]


def test_agent_handles_a_refusal(conn, indexed, embedder):
    client, _ = fake_claude([{"content": [], "stop_reason": "refusal"}])
    result = _ask(client, conn, indexed, embedder, "Something declined")
    assert result.answer.startswith("Claude declined") and result.citations == []


def test_api_indexes_searches_and_chats_with_memory(conn, settings, sample_repo, embedder):
    client, requests = fake_claude([
        tool_use("toolu_1", "find_symbol", {"name": "total"}),
        text("Tax is added in Order.total (app/models.py:15)."),
        text("Discounts are applied by apply_discount."),
    ])
    app = create_app(settings, embedder=embedder, llm_client=client)
    with TestClient(app) as http:
        assert http.get("/health").json()["status"] == "ok"

        created = http.post("/repos", json={"url": str(sample_repo)})
        assert created.status_code == 202
        repo_id = created.json()["id"]
        repo = http.get(f"/repos/{repo_id}").json()  # indexing ran as a background task
        assert repo["status"] == "ready"
        assert repo["index_runs"][0]["files_added"] == 3

        results = http.post(
            f"/repos/{repo_id}/search", json={"query": "charge a card", "mode": "keyword"}
        ).json()["results"]
        assert results[0]["path"] == "app/payments.js"

        first = http.post("/chat", json={"repo_id": repo_id, "question": "Where is tax added?"})
        assert first.status_code == 200, first.text
        body = first.json()
        assert body["citations"] == [{
            "cited": "app/models.py:15", "path": "app/models.py", "start_line": 15,
            "end_line": 15, "exists": True, "grounded": True, "verified": True,
        }]

        follow_up = http.post("/chat", json={
            "repo_id": repo_id, "question": "And discounts?",
            "conversation_id": body["conversation_id"],
        })
        assert follow_up.status_code == 200
        replayed = requests[-1]["body"]["messages"]
        assert replayed[0] == {"role": "user", "content": "Where is tax added?"}
        assert replayed[1]["role"] == "assistant" and "Order.total" in replayed[1]["content"]
        assert replayed[2] == {"role": "user", "content": "And discounts?"}

        conversation = http.get(f"/conversations/{body['conversation_id']}").json()
        assert [m["role"] for m in conversation["messages"]] == [
            "user", "assistant", "user", "assistant"
        ]

        assert http.post("/repos", json={"url": "ftp://example.com/x"}).status_code == 422
        assert http.post("/repos", json={"url": "psf/requests", "ref": "-x"}).status_code == 422
        assert http.get("/repos/999").status_code == 404
        assert http.post("/chat", json={"repo_id": 999, "question": "x"}).status_code == 404
