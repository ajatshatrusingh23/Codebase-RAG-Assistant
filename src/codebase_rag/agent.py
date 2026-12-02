"""The question-answering agent: Claude with code-search tools, in an explicit tool-use loop.

The loop is written out (rather than using the SDK's beta tool runner) to keep three
guarantees in our own code: a hard cap on tool rounds with a forced final answer, a record
of every line the model was shown (for citation checks), and explicit handling of refusals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import anthropic

from .citations import Citation, check_citations
from .tools import TOOLS, ToolContext

# Server-side fallback: if Claude declines a request for policy reasons, the API retries it
# on Anthropic's recommended fallback model instead of returning the refusal.
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """You answer questions about the {name} repository at commit {commit}.

Use the tools to look at the code before you answer; do not rely on what you remember about \
other versions of this project. Search with natural language or identifiers, and read the \
surrounding lines when a search result is cut off.

Cite the code behind each claim as path:start-end, for example src/app/main.py:12-30, using \
the paths and line numbers the tools show. Cite only lines a tool has shown you. If the code \
you found does not answer the question, say what you checked and what is missing.

Lead with the direct answer, then the supporting detail."""

FINAL_ROUND_NOTE = (
    "You have used all of your tool calls. Answer now from the code you have already seen."
)


class AgentError(Exception):
    """The model could not be reached (missing credentials, network, API error)."""


@dataclass
class AgentResult:
    answer: str
    citations: list[Citation]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str | None = None
    model: str | None = None


def _add_usage(total: dict[str, int], usage: Any) -> None:
    for key in (
        "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
    ):
        total[key] = total.get(key, 0) + (getattr(usage, key, None) or 0)


def answer_question(
    client: anthropic.Anthropic,
    tools: ToolContext,
    question: str,
    *,
    repo_name: str,
    commit: str,
    history: list[dict[str, str]] | None = None,
    model: str = "claude-opus-5-5",
    effort: str = "high",
    max_tokens: int = 16000,
    max_tool_rounds: int = 8,
) -> AgentResult:
    """Answer `question`, calling tools as needed. `history` holds earlier text-only turns."""
    system = SYSTEM_PROMPT.format(name=repo_name, commit=commit[:12])
    messages: list[dict[str, Any]] = [*(history or []), {"role": "user", "content": question}]
    trace: list[dict[str, Any]] = []
    usage: dict[str, int] = {}
    rounds = 0

    while True:
        final_round = rounds >= max_tool_rounds
        try:
            response = client.beta.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                tools=TOOLS,
                tool_choice={"type": "none"} if final_round else {"type": "auto"},
                messages=messages,
                output_config={"effort": effort},
                cache_control={"type": "ephemeral"},  # cache the growing prefix across rounds
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise AgentError("Claude API credentials are missing or invalid") from exc
        except anthropic.APIError as exc:
            raise AgentError(f"Claude API error: {exc}") from exc
        except TypeError as exc:
            # The SDK raises a plain TypeError when it finds no credentials at all.
            if "authentication" not in str(exc):
                raise
            raise AgentError(
                "Claude API credentials are not configured; set ANTHROPIC_API_KEY"
            ) from exc
        _add_usage(usage, response.usage)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            answer = "Claude declined to answer this question" + (
                f" (category: {category})." if category else "."
            )
            return AgentResult(answer, [], trace, usage, response.stop_reason, response.model)

        tool_uses = [block for block in response.content if block.type == "tool_use"]
        if response.stop_reason == "tool_use" and tool_uses:
            # Append the whole response (thinking blocks included) so history stays append-only.
            messages.append({"role": "assistant", "content": response.content})
            results: list[dict[str, Any]] = []
            for block in tool_uses:
                output, is_error = tools.run(block.name, dict(block.input))
                trace.append(
                    {"tool": block.name, "input": block.input, "is_error": is_error,
                     "output_chars": len(output)}
                )
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": output,
                     "is_error": is_error}
                )
            rounds += 1
            if rounds >= max_tool_rounds:
                results.append({"type": "text", "text": FINAL_ROUND_NOTE})
            messages.append({"role": "user", "content": results})
            continue

        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue

        answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
        if response.stop_reason == "max_tokens":
            answer += "\n\n[The answer was cut off at the output token limit.]"
        citations = check_citations(answer, tools.line_counts, tools.seen)
        return AgentResult(answer, citations, trace, usage, response.stop_reason, response.model)
