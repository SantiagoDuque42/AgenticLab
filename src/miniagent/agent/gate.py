"""The gate every tool call passes through: hooks + policy -> allow, ask or deny.

    model asks for a tool
      -> pre-tool hooks       (floor, paths, network, your scripts)
      -> policy rules         (permissions.toml)
      -> strictest decision   deny > ask > allow
      -> ask? a person says yes or no (or nobody can: deny)
      -> run the tool, or return "permission denied" to the model as a tool error
      -> post-tool hooks      (redact secrets)
      -> back to the model

Every decision that isn't a plain default "allow" becomes a PermissionEvent, which
the loop writes to the transcript and the CLI prints. That's the "blocked and
logged" half of the Stage 4 deliverable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from miniagent.agent.hooks import PostHook, PreHook, ToolCall, default_pre_hooks, redact_secrets
from miniagent.agent.permissions import Decision, Policy, Verdict, load_policy, strictest
from miniagent.agent.tools import ToolOutput

# Asked a person about `call`, because of `reasons`: True = go ahead.
Approver = Callable[[ToolCall, list[Verdict]], bool]


@dataclass
class PermissionEvent:
    tool: str
    input: dict[str, Any]
    decision: Decision  # the final outcome: "allow" (incl. approved asks) or "deny"
    asked: bool  # a person was (or would have been) asked
    verdicts: list[Verdict]  # the opinions that made it more than a plain allow

    @property
    def reason(self) -> str:
        return "; ".join(f"{v.reason} [{v.source}]" for v in self.verdicts)


def _file_tool_hint(call: ToolCall, reasons: list[Verdict]) -> str:
    """When the only problem is that the shell guard can't tell where a command
    writes, say that the file tools are the sanctioned route. Without this, a careful
    model reads "needs approval" as a boundary and stops (progpy-x3 eval: 2 of 3 runs
    left a one-line edit undone and failed)."""
    if call.name != "bash" or not all(v.source == "hook:paths" for v in reasons):
        return ""
    return (
        " This is only about the shell command: the guard can't check where it writes."
        " Using write_file or edit_file for a file inside the workspace is not a"
        " workaround but the intended way, and it is checked separately."
    )


@dataclass
class GateResult:
    allowed: bool
    message: str = ""  # for the model when denied


@dataclass
class ToolGate:
    policy: Policy
    pre_hooks: list[PreHook]
    post_hooks: list[PostHook] = field(default_factory=lambda: [redact_secrets])
    # None = unattended: nobody can answer, so "ask" means "deny".
    approver: Approver | None = None
    events: list[PermissionEvent] = field(default_factory=list)

    @classmethod
    def from_policy(cls, policy: Policy | None = None, approver: Approver | None = None):
        policy = policy or load_policy()
        return cls(policy, default_pre_hooks(policy), approver=approver)

    def evaluate(self, call: ToolCall) -> list[Verdict]:
        """Every opinion about a call, policy first, then hooks. Nothing runs, nothing
        is logged: `miniagent check` uses this for a dry run."""
        verdicts = self.policy.check(call.name, call.input)
        for hook in self.pre_hooks:
            verdict = hook(call)
            if verdict is not None:
                verdicts.append(verdict)
        return verdicts

    def check(self, call: ToolCall) -> GateResult:
        verdicts = self.evaluate(call)
        decision = strictest(*(v.decision for v in verdicts))
        # Keep only the opinions that explain the outcome: for a deny, the denies.
        reasons = [v for v in verdicts if v.decision == decision]

        if decision == "allow":
            # A tool's default "allow" is the normal case: not worth an event. An
            # explicit allow from a hook (your script vouching for a call) is.
            explicit = [v for v in reasons if not v.source.startswith("policy:tools.")]
            if explicit:
                self.events.append(PermissionEvent(call.name, call.input, "allow", False, explicit))
            return GateResult(True)

        if decision == "ask":
            approved = self.approver is not None and self.approver(call, reasons)
            final: Decision = "allow" if approved else "deny"
            self.events.append(PermissionEvent(call.name, call.input, final, True, reasons))
            if approved:
                return GateResult(True)
            why = "; ".join(v.reason for v in reasons)
            if self.approver is None:
                return GateResult(
                    False,
                    f"Permission denied: this needs a person's approval ({why}), and this "
                    "run is unattended. Find a way to finish the task without it, or "
                    "explain in your final answer what you would need."
                    + _file_tool_hint(call, reasons),
                )
            return GateResult(
                False, f"Permission denied: the user declined this call ({why}). Do not retry it."
            )

        self.events.append(PermissionEvent(call.name, call.input, "deny", False, reasons))
        why = "; ".join(v.reason for v in reasons)
        return GateResult(
            False,
            f"Permission denied by miniagent's policy: {why}. This is not a transient error; "
            "do not retry the same call. Work inside the workspace, or say in your final "
            "answer what you could not do.",
        )

    def after(self, call: ToolCall, output: ToolOutput) -> ToolOutput:
        for hook in self.post_hooks:
            new = hook(call, output)
            if new.text != output.text:
                self.events.append(
                    PermissionEvent(
                        call.name,
                        call.input,
                        "allow",
                        False,
                        [Verdict("allow", "secrets redacted from the output", "hook:post")],
                    )
                )
            output = new
        return output

    def drain(self) -> list[PermissionEvent]:
        events, self.events = self.events, []
        return events
