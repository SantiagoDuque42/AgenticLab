"""The agent loop: ask the model, run the tools it asks for, repeat.

This is a hand-rolled loop on the raw Messages API on purpose. The SDK's tool runner
would hide exactly the parts this project exists to learn: when to stop, what goes
back into the conversation, and what each step costs.
Read docs/milestone-1-walkthrough.md alongside this file, and
docs/stage-3-walkthrough.md for how the conversation is kept small (ContextManager).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import anthropic

from miniagent.agent.context import ContextEvent, ContextManager
from miniagent.agent.gate import PermissionEvent, ToolGate
from miniagent.agent.hooks import ToolCall
from miniagent.agent.pricing import cost_usd
from miniagent.agent.tools import CommandRunner, ToolOutput, execute_tool, tool_schemas
from miniagent.agent.types import AgentConfig, RunResult, StopReason


class MessagesClient(Protocol):
    """The one slice of `anthropic.Anthropic` the loop uses. Tests pass a fake."""

    @property
    def messages(self) -> Any: ...


StepCallback = Callable[[int, Any, list[dict[str, Any]]], None]
ContextCallback = Callable[[int, ContextEvent], None]
PermissionCallback = Callable[[int, PermissionEvent], None]


def run_agent(
    task_id: str,
    task_prompt: str,
    repo_path: Path,
    config: AgentConfig,
    *,
    client: MessagesClient | None = None,
    transcript_path: Path | None = None,
    on_step: StepCallback | None = None,
    on_context: ContextCallback | None = None,
    sandbox: CommandRunner | None = None,
    gate: ToolGate | None = None,
    on_permission: PermissionCallback | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> RunResult:
    """Run the agent on one task inside `repo_path` and return what happened.

    A pure function of its inputs: no globals, no working-directory changes. That is
    what lets the orchestrator later run many of these in parallel.

    With `sandbox`, shell commands and tests run there (a container with `repo_path`
    mounted) instead of on the host. The caller starts and stops it.

    Every tool call passes through `gate` (docs/stage-4-permissions-walkthrough.md).
    Without one, the default policy applies, unattended: anything that would need a
    person's approval is denied.

    `should_stop` is checked before every step: the eval runner uses it to end runs
    in worker threads cleanly on Ctrl+C (a signal only reaches the main thread).
    """
    gate = gate or ToolGate.from_policy()
    ctx = ContextManager(
        task_prompt,
        config.context,
        model=config.model,
        system_prompt=config.resolved_system_prompt,
        tools=tool_schemas(config.tools),
        repo_path=repo_path,
    )
    result = RunResult(
        task_id=task_id,
        repo_path=repo_path,
        stop_reason=StopReason.STEP_LIMIT,
        transcript_path=transcript_path,
    )
    started = time.monotonic()
    warned = False  # the budget warning is given at most once per run
    transcript = _Transcript(transcript_path)
    transcript.write(
        {
            "event": "start",
            "task_id": task_id,
            "prompt": task_prompt,
            "config": config.model_dump(),
        }
    )

    try:
        # Created inside the try: a missing API key surfaces as a clean ERROR result.
        client = client or anthropic.Anthropic()
        for step in range(1, config.max_steps + 1):
            if should_stop and should_stop():
                result.stop_reason = StopReason.INTERRUPTED
                result.summary = "stopped by the harness"
                break
            if time.monotonic() - started > config.timeout_s:
                result.stop_reason = StopReason.TIMEOUT
                break
            if _over_budget(result, config):
                result.stop_reason = StopReason.BUDGET
                result.summary = f"stopped at the cost cap: ${result.cost_usd:.4f}"
                break

            # Context management runs before every request: it may clear old tool
            # output or compact the history (which itself costs a model call).
            for event in ctx.prepare(client):
                result.clears += event.kind == "clear"
                result.compactions += event.kind == "compact"
                transcript.write({"event": "context", "step": step, **vars(event)})
                if on_context:
                    on_context(step, event)
            for usage in ctx.extra_usage:
                _add_usage(result, usage, config.model)
            ctx.extra_usage.clear()
            estimated = ctx.estimated_tokens

            # Wall-clock timings go in the transcript so traces can be rebuilt from it
            # later (miniagent/observability/traces.py): the transcript is the record,
            # a trace backend is just one way to look at it.
            step_started = time.time()
            response = _create(client, _request(config, ctx))
            model_s = time.time() - step_started
            result.steps = step
            _add_usage(result, response.usage, config.model)

            # Append the assistant turn exactly as returned (all blocks, not just text).
            ctx.record_response(response.content, response.usage)

            tool_durations: list[float] = []
            tool_results = _run_tool_calls(
                response.content, repo_path, config, sandbox, ctx, gate, tool_durations
            )
            for event in gate.drain():
                result.denied_calls += event.decision == "deny"
                result.approved_calls += event.asked and event.decision == "allow"
                transcript.write(
                    {
                        "event": "permission",
                        "step": step,
                        "tool": event.tool,
                        "input": event.input,
                        "decision": event.decision,
                        "asked": event.asked,
                        "reasons": [vars(v) for v in event.verdicts],
                    }
                )
                if on_permission:
                    on_permission(step, event)
            transcript.write(
                {
                    "event": "step",
                    "step": step,
                    "stop_reason": response.stop_reason,
                    "content": [b.model_dump() for b in response.content],
                    "tool_results": tool_results,
                    "usage": response.usage.model_dump(),
                    # Estimated size before sending vs. what the API measured, to see
                    # how good the estimate is (see the walkthrough).
                    "context_estimate": estimated,
                    "context_actual": _request_size(response.usage),
                    "server_edits": _server_edits(response),
                    "started_at": step_started,
                    "model_s": round(model_s, 3),
                    # One per tool_results entry, same order. Kept out of tool_results
                    # because those dicts are sent to the API as they are.
                    "tool_durations_s": tool_durations,
                }
            )
            if on_step:
                on_step(step, response, tool_results)

            if response.stop_reason == "tool_use":
                # All results from one assistant turn go back in ONE user message.
                warning = None
                if not warned:
                    warning = _budget_warning(config, step, time.monotonic() - started)
                if warning:
                    warned = True
                    transcript.write({"event": "budget_warning", "step": step, "text": warning})
                    ctx.add_tool_results([*tool_results, {"type": "text", "text": warning}])
                else:
                    ctx.add_tool_results(tool_results)
                continue

            if response.stop_reason == "end_turn":
                result.stop_reason = StopReason.FINISHED
                result.summary = _text_of(response.content)
            else:
                # max_tokens, refusal, or anything new: stop and record why.
                result.stop_reason = StopReason.ERROR
                result.summary = f"model stopped with stop_reason={response.stop_reason}"
            break
    except anthropic.AnthropicError as exc:
        result.stop_reason = StopReason.ERROR
        result.summary = f"{type(exc).__name__}: {exc}"
    except KeyboardInterrupt:
        # Ctrl+C is a normal way to end a run you've seen enough of. Return what it
        # cost so far instead of a traceback; the caller still stops the sandbox.
        result.stop_reason = StopReason.INTERRUPTED
        result.summary = "stopped with Ctrl+C"
    finally:
        result.peak_context_tokens = ctx.peak_tokens
        result.wall_time_s = round(time.monotonic() - started, 2)
        if ctx.notes:
            transcript.write({"event": "notes", "notes": ctx.notes})
        transcript.write({"event": "end", "result": result.model_dump(mode="json")})

    return result


def _request(config: AgentConfig, ctx: ContextManager) -> dict[str, Any]:
    """Build the Messages API arguments for one step."""
    request: dict[str, Any] = {
        "model": config.model,
        "max_tokens": config.max_tokens,
        "system": ctx.system,
        "tools": ctx.tools,
        "messages": ctx.wire(),
        # Automatic prompt caching: the API caches the longest stable prefix
        # (tools, system, earlier messages). Every step resends the whole history,
        # so from step 2 on most input tokens are cache reads at ~0.1x price.
        "cache_control": {"type": "ephemeral"},
        **ctx.request_params(),
    }
    if config.effort:
        request["output_config"] = {"effort": config.effort}
    return request


def _create(client: MessagesClient, request: dict[str, Any]) -> Any:
    # Beta features (server-side context editing) live on the beta endpoint.
    if "betas" in request:
        return client.beta.messages.create(**request)
    return client.messages.create(**request)


def _request_size(usage: Any) -> int:
    return (
        usage.input_tokens
        + (usage.cache_read_input_tokens or 0)
        + (usage.cache_creation_input_tokens or 0)
    )


def _server_edits(response: Any) -> list[dict[str, Any]]:
    managed = getattr(response, "context_management", None)
    if not managed:
        return []
    return [edit.model_dump() for edit in managed.applied_edits]


BUDGET_WARNING_FRACTION = 0.25


def _budget_warning(config: AgentConfig, step: int, elapsed_s: float) -> str | None:
    """A one-time note when a quarter or less of the run's time or steps is left.

    The model can't see the clock or the step counter. Without this, a run can spend
    its whole budget exploring in /tmp and stop before putting anything in the repo:
    in the fleet-x3 eval, a run had a prototype that met the bar on validation and
    timed out before writing it into the code that gets graded.
    """
    time_left = config.timeout_s - elapsed_s
    steps_left = config.max_steps - step
    low_time = time_left <= BUDGET_WARNING_FRACTION * config.timeout_s
    low_steps = steps_left <= BUDGET_WARNING_FRACTION * config.max_steps
    if not (low_time or low_steps):
        return None
    return (
        f"[miniagent] Budget: about {max(time_left, 0) / 60:.0f} min and {steps_left} steps "
        "left in this run. The run then stops and only the files in the repo are graded. "
        "If your best working version is not in the repo yet (for example, it is only in "
        "/tmp), put it there now, run the tests, and finish."
    )


def _over_budget(result: RunResult, config: AgentConfig) -> bool:
    return (
        config.max_cost_usd is not None
        and result.cost_usd is not None
        and result.cost_usd >= config.max_cost_usd
    )


def _run_tool_calls(
    content: list[Any],
    repo_path: Path,
    config: AgentConfig,
    sandbox: CommandRunner | None = None,
    ctx: ContextManager | None = None,
    gate: ToolGate | None = None,
    durations: list[float] | None = None,
) -> list[dict[str, Any]]:
    gate = gate or ToolGate.from_policy()
    results = []
    for block in content:
        if block.type != "tool_use":
            continue
        started = time.time()
        if block.name == "notes" and ctx is not None and ctx.config.notes:
            # Notes are harness state, not a file in the repo: they live in the
            # context manager so compaction can carry them over.
            output = ToolOutput(*ctx.run_notes(block.input))
        else:
            call = ToolCall(block.name, block.input, repo_path, sandboxed=sandbox is not None)
            verdict = gate.check(call)
            if not verdict.allowed:
                # A refusal is an answer, not a crash: the model reads why and adapts.
                output = ToolOutput(verdict.message, is_error=True)
            else:
                output = execute_tool(
                    block.name,
                    block.input,
                    repo_path,
                    test_command=config.test_command,
                    test_timeout_s=config.test_timeout_s,
                    share_python_env=config.share_python_env,
                    sandbox=sandbox,
                )
                output = gate.after(call, output)
        results.append(
            {
                "type": "tool_result",
                "tool_use_id": block.id,  # must match the tool_use block it answers
                "content": output.text,
                "is_error": output.is_error,
            }
        )
        if durations is not None:
            durations.append(round(time.time() - started, 3))
    return results


def _add_usage(result: RunResult, usage: Any, model: str) -> None:
    # Cached tokens are reported separately from `input_tokens`; count all of them
    # so each kind is priced correctly.
    result.input_tokens += usage.input_tokens
    result.cache_read_tokens += usage.cache_read_input_tokens or 0
    result.cache_write_tokens += usage.cache_creation_input_tokens or 0
    result.output_tokens += usage.output_tokens
    result.cost_usd = cost_usd(
        model,
        result.input_tokens,
        result.cache_read_tokens,
        result.cache_write_tokens,
        result.output_tokens,
    )


def _text_of(content: list[Any]) -> str:
    return "\n".join(b.text for b in content if b.type == "text").strip()


class _Transcript:
    """Append-only JSONL log: one line per event, flushed as it happens, so a crash
    mid-run still leaves everything up to the crash on disk."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def write(self, record: dict[str, Any]) -> None:
        if self.path:
            append_record(self.path, record)


def append_record(path: Path, record: dict[str, Any]) -> None:
    """Add one event to a transcript, stamped with the wall-clock time (`ts`, Unix
    seconds). The harness uses it too, to add the grade after a run ends."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": round(time.time(), 3), **record}, default=str) + "\n")
