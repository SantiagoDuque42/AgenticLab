"""A scripted stand-in for the Anthropic client: no API key, no cost, deterministic.

It returns real `anthropic.types.Message` objects, so the loop runs against the same
types it gets from the API. Tests use it to drive whole runs; `miniagent eval
--dry-run` uses it to exercise the full eval pipeline (workspaces, sandbox, grading,
results store, traces) for free before you spend money on a real model.
"""

from __future__ import annotations

from typing import Any

from anthropic.types import Message

# Per call. Chosen so that, priced as Haiku 5.5, one step costs a visible but tiny
# amount, which lets tests check that costs add up.
FAKE_USAGE = {
    "input_tokens": 100,
    "output_tokens": 20,
    "cache_read_input_tokens": 50,
    "cache_creation_input_tokens": 10,
}


def message(content: list[dict[str, Any]], stop_reason: str) -> Message:
    return Message.model_validate(
        {
            "id": "msg_fake",
            "type": "message",
            "role": "assistant",
            "model": "fake",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": FAKE_USAGE,
        }
    )


def tool_call(call_id: str, name: str, tool_input: dict[str, Any]) -> Message:
    block = {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}
    return message([block], "tool_use")


def text(reply: str) -> Message:
    return message([{"type": "text", "text": reply}], "end_turn")


class _Messages:
    def __init__(self, script: list[Message]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Message:
        # Copy the message list: the loop keeps appending to the same list object.
        self.requests.append({**request, "messages": list(request["messages"])})
        if not self.script:
            return text("(script exhausted)")
        return self.script.pop(0)


class ScriptedClient:
    """Answers each model call with the next message of `script`."""

    def __init__(self, script: list[Message]) -> None:
        self.messages = _Messages(script)


def dry_run_client() -> ScriptedClient:
    """What `eval --dry-run` uses: look around once, run the tests, then stop.

    It never fixes anything, so every task should FAIL with `tests_red`. That is the
    point: a dry run checks the plumbing, not the agent."""
    return ScriptedClient(
        [
            tool_call("dry1", "list_dir", {"path": "."}),
            tool_call("dry2", "run_tests", {}),
            text("Dry run: no model was called, nothing was changed."),
        ]
    )
