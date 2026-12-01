"""The permission policy: data that says which tool calls are allowed, asked or denied.

The policy is plain data (permissions.toml), checked by pure functions with no side
effects. Code that has to *look* at a call to judge it (parse a shell command, resolve
a path, run your own script) lives in hooks.py; the gate (gate.py) combines both.
Splitting it this way means you change what is allowed by editing a file, and
change how a call is inspected by writing code. See
docs/stage-4-permissions-walkthrough.md.
"""

from __future__ import annotations

import fnmatch
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Decision = Literal["allow", "ask", "deny"]
# Strictest wins when several rules or hooks speak about one call.
_RANK: dict[str, int] = {"allow": 0, "ask": 1, "deny": 2}

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[1] / "permissions.toml"

# Which argument of each built-in tool is a path, and whether the tool reads or writes it.
READ_PATH_TOOLS = {"read_file": "path", "list_dir": "path", "grep": "path"}
WRITE_PATH_TOOLS = {"edit_file": "path", "write_file": "path"}


def strictest(*decisions: Decision) -> Decision:
    return max(decisions, key=_RANK.__getitem__, default="allow")


@dataclass(frozen=True)
class Verdict:
    """One opinion about one call: a rule's or a hook's, with who said it and why."""

    decision: Decision
    reason: str
    source: str  # "policy:bash", "policy:files", "hook:network", ...


# --- The policy file, validated ------------------------------------------------------
# Pydantic with extra="forbid": a typo such as `deny_reads` is an error at startup
# instead of a rule that silently never applies. For a security config that matters
# more than anywhere else.


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BashRule(_Strict):
    pattern: str
    decision: Decision
    reason: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)  # a bad regex fails at load time, not mid-run
        except re.error as exc:
            raise ValueError(f"bad regex {value!r}: {exc}") from exc
        return value


class FileRules(_Strict):
    deny_read: list[str] = Field(default_factory=list)
    deny_write: list[str] = Field(default_factory=list)
    ask_write: list[str] = Field(default_factory=list)


class NetworkRules(_Strict):
    allowed_hosts: list[str] = Field(default_factory=list)


class CommandHookSpec(_Strict):
    command: str
    tools: list[str] | None = None  # None = every tool
    timeout_s: int = 10


class HookSpecs(_Strict):
    pre_tool: list[CommandHookSpec] = Field(default_factory=list)


class Policy(_Strict):
    tools: dict[str, Decision] = Field(default_factory=lambda: {"default": "ask"})
    files: FileRules = Field(default_factory=FileRules)
    network: NetworkRules = Field(default_factory=NetworkRules)
    bash: list[BashRule] = Field(default_factory=list)
    hooks: HookSpecs = Field(default_factory=HookSpecs)
    # Where the file came from; relative hook commands run from its folder.
    source: Path | None = None

    # -- the checks -------------------------------------------------------------------

    def check(self, tool: str, tool_input: dict[str, Any]) -> list[Verdict]:
        """Every rule in the policy that has an opinion about this call.

        The tool's own default always speaks; file and command rules add to it.
        The caller takes the strictest.
        """
        default = self.tools.get(tool, self.tools.get("default", "ask"))
        verdicts = [Verdict(default, f"default for {tool}", f"policy:tools.{tool}")]
        if tool in READ_PATH_TOOLS and tool_input.get(READ_PATH_TOOLS[tool]):
            path = tool_input[READ_PATH_TOOLS[tool]]
            if self.read_denied(path):
                verdicts.append(Verdict("deny", f"{path} may hold secrets", "policy:files"))
        if tool in WRITE_PATH_TOOLS:
            path = tool_input.get(WRITE_PATH_TOOLS[tool], "")
            if matches(path, self.files.deny_write):
                verdicts.append(Verdict("deny", f"{path} is write-protected", "policy:files"))
            elif matches(path, self.files.ask_write):
                verdicts.append(Verdict("ask", f"writing {path}", "policy:files"))
        if tool == "bash":
            command = tool_input.get("command", "")
            for rule in self.bash:
                if re.search(rule.pattern, command):
                    verdicts.append(Verdict(rule.decision, rule.reason, "policy:bash"))
        return verdicts

    def read_denied(self, path: str) -> bool:
        return matches(path, self.files.deny_read)

    def host_allowed(self, host: str) -> bool:
        host = host.lower().rstrip(".")
        return any(host == h or host.endswith("." + h) for h in self.network.allowed_hosts)


def matches(path: str, patterns: list[str]) -> bool:
    """gitignore-style matching; the last pattern that matches decides.

    A pattern without "/" is tested against the file name, so "*.pem" catches
    "certs/server.pem". With "/" it is tested against the whole relative path.
    "!pattern" re-includes, so [".env.*", "!.env.example"] blocks .env.local but
    not .env.example.
    """
    rel = PurePosixPath(path.replace("\\", "/"))
    parts = [p for p in rel.parts if p not in (".", "/")]
    if not parts:
        return False
    full, name = "/".join(parts), parts[-1]
    result = False
    for pattern in patterns:
        negate = pattern.startswith("!")
        pat = pattern[1:] if negate else pattern
        target = full if "/" in pat else name
        # A name pattern also matches any folder on the way: ".git" catches ".git/config".
        hit = fnmatch.fnmatchcase(target, pat) or (
            "/" not in pat and any(fnmatch.fnmatchcase(p, pat) for p in parts[:-1])
        )
        if hit:
            result = not negate
    return result


def load_policy(path: Path | None = None) -> Policy:
    """Read and validate a policy file. No path: the one that ships with miniagent."""
    path = (path or DEFAULT_POLICY_PATH).expanduser().resolve()
    with path.open("rb") as f:
        data = tomllib.load(f)
    return Policy.model_validate({**data, "source": path})
