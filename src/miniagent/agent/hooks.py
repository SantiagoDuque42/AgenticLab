"""Hooks: code that runs before and after every tool call.

A pre-tool hook looks at a call and returns a Verdict (allow, ask, deny) or None for
"no opinion". A post-tool hook gets the output and may change it before the model
sees it. The gate (gate.py) runs them; the policy (permissions.py) feeds them data.

Built-in pre-tool hooks:
    floor       the non-negotiable guard from tools.py (git writes, rm -rf /, sudo, ...)
    paths       commands that change or read files outside the workspace
    network     URLs to hosts not in the allowlist
    CommandHook your own script, configured in permissions.toml

Built-in post-tool hook:
    redact_secrets  API keys and tokens in tool output never reach the model

These parse shell commands, which can never be done perfectly: `bash -c "$(echo cm0=
| base64 -d) -rf /"` defeats any parser. So hooks are a policy and audit layer that
catches honest mistakes and tells the model why. The Docker sandbox is the boundary
that holds when the hooks miss. See docs/stage-4-permissions-walkthrough.md.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from miniagent.agent.permissions import CommandHookSpec, Policy, Verdict
from miniagent.agent.tools import SECRET_ENV_PREFIXES, ToolOutput, blocked_reason

SANDBOX_WORKDIR = "/work"


@dataclass(frozen=True)
class ToolCall:
    """Everything a hook may look at. `repo_path` is the workspace on this machine."""

    name: str
    input: dict[str, Any]
    repo_path: Path
    sandboxed: bool = False

    @property
    def command_cwd(self) -> str:
        """Where a bash command starts: /work in the container, the workspace on the host."""
        return SANDBOX_WORKDIR if self.sandboxed else str(self.repo_path.resolve())

    @property
    def writable_roots(self) -> list[str]:
        # In the container /tmp is a private tmpfs that dies with it, so it's fair game.
        # On the host /tmp is shared with everything else you run, so it's not.
        roots = [self.command_cwd]
        if self.sandboxed:
            roots.append("/tmp")
        return roots


PreHook = Callable[[ToolCall], Verdict | None]
PostHook = Callable[[ToolCall, ToolOutput], ToolOutput]


# --- floor ---------------------------------------------------------------------------


def floor_hook(call: ToolCall) -> Verdict | None:
    """tools.bash already refuses these. Running the same check here as well means the
    refusal is logged and shown like every other permission decision."""
    if call.name != "bash":
        return None
    reason = blocked_reason(call.input.get("command", ""))
    return Verdict("deny", reason, "hook:floor") if reason else None


# --- paths ---------------------------------------------------------------------------

# Commands whose path arguments get written, moved or deleted.
_WRITERS = {
    "rm", "rmdir", "unlink", "shred", "mv", "cp", "ln", "install", "touch", "mkdir",
    "truncate", "chmod", "chown", "chgrp", "tee", "rsync",
}  # fmt: skip
# A token made only of these characters ends a simple command: ";", "&&", "|", a newline.
_SEPARATOR_CHARS = set(";&|()\n")
_PUNCTUATION = "();<>|&\n"
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
_REDIRECTS = {">", ">>", ">|", "&>", "&>>"}
_HARMLESS_TARGETS = {"/dev/null", "/dev/stdout", "/dev/stderr"}


def path_guard(policy: Policy) -> PreHook:
    """Deny bash commands that write outside the workspace or read secret files.

    The plan's demo case is `rm -rf` outside the repo. In the container that would only
    hit the container's own read-only files; on the host (`--sandbox none`) it would
    hit yours. This hook stops both and says why.
    """

    def hook(call: ToolCall) -> Verdict | None:
        if call.name != "bash":
            return None
        try:
            segments = _segments(call.input.get("command", ""))
        except ValueError:
            return Verdict("ask", "the command could not be parsed", "hook:paths")
        cwd = call.command_cwd
        for words, redirect_targets in segments:
            if not words and not redirect_targets:
                continue
            program = posixpath.basename(words[0]) if words else ""
            if program == "cd":
                cwd = _resolve(words[1] if len(words) > 1 else "~", cwd) or "?"
                continue
            targets = list(redirect_targets)
            args = [w for w in words[1:] if not w.startswith("-")]
            if program in _WRITERS:
                targets += args
            elif program == "find" and {"-delete", "-exec", "-execdir"} & set(words):
                targets += args[:1] or ["."]
            elif program == "sed" and any(w.startswith("-i") for w in words):
                targets += args[1:]
            elif program == "dd":
                targets += [w[3:] for w in words if w.startswith("of=")]
            for target in targets:
                verdict = _check_write(target, cwd, call)
                if verdict:
                    return verdict
            for word in args:
                if _looks_like_path(word) and _is_secret(word, cwd, call, policy):
                    return Verdict("deny", f"{word} may hold secrets", "hook:paths")
        return None

    return hook


def _segments(command: str) -> list[tuple[list[str], list[str]]]:
    """Split a command line into simple commands: (words, redirect targets) each.

    shlex handles quoting the way a POSIX shell does, so `rm "my file"` is one
    argument and `echo "a; rm -rf /"` is not two commands. Listing ";&|<>()" and the
    newline as punctuation makes them separate tokens even without spaces around
    them; a newline inside quotes stays part of the quoted word.
    """
    lexer = shlex.shlex(_strip_heredocs(command), posix=True, punctuation_chars=_PUNCTUATION)
    lexer.whitespace = " \t\r"  # not "\n": a newline separates commands
    lexer.whitespace_split = True
    lexer.commenters = ""
    tokens = list(lexer)  # raises ValueError on an unclosed quote
    segments: list[tuple[list[str], list[str]]] = [([], [])]
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if set(token) <= _SEPARATOR_CHARS:
            segments.append(([], []))
        elif token in _REDIRECTS and i + 1 < len(tokens):
            segments[-1][1].append(tokens[i + 1])
            i += 1
        elif token in ("<", ">&", "<&", "<<", "<<-", "<<<"):
            i += 1  # input redirect or fd duplication (2>&1): the next token is not a write
        else:
            segments[-1][0].append(token)
        i += 1
    return segments


def _strip_heredocs(command: str) -> str:
    """Drop here-document bodies, which are data, not commands.

    Agents often write files with `cat > /tmp/exp.py << 'EOF' ... EOF`. The Python in
    the body would confuse the parser (an apostrophe in "don't" looks like an open
    quote, a `>` in a comparison looks like a redirect). The `cat > target` line
    itself stays, so where the file goes is still checked.
    """
    out: list[str] = []
    waiting: list[str] = []  # delimiters of heredocs whose bodies come next
    for line in command.split("\n"):
        if waiting:
            if line.strip() == waiting[0]:
                waiting.pop(0)
            continue
        out.append(line)
        waiting += [m.group(2) for m in _HEREDOC.finditer(line)]
    return "\n".join(out)


def _resolve(word: str, cwd: str) -> str | None:
    """The absolute path a shell word points to, or None if it can't be known here."""
    if word.startswith("~") or re.match(r"\$\{?HOME\b", word):
        return "/home/~"  # some home folder: never inside the workspace
    if "$" in word or "`" in word:
        return None  # a variable or command substitution: unknown until it runs
    if cwd == "?":
        return None
    return posixpath.normpath(posixpath.join(cwd, word))


def _inside(path: str, roots: list[str]) -> bool:
    return any(path == r or path.startswith(r.rstrip("/") + "/") for r in roots)


def _check_write(target: str, cwd: str, call: ToolCall) -> Verdict | None:
    if target in _HARMLESS_TARGETS or target.isdigit():
        return None
    path = _resolve(target, cwd)
    if path is None:
        if call.sandboxed and ".git" not in posixpath.normpath(target).split("/"):
            # In the container an unknown target can only land in the mounted
            # workspace or /tmp: the root filesystem is read-only and nothing else is
            # mounted, so the container already enforces what this check would. Asking
            # here refused harmless writes after `cd "$(pwd)"` (progpy-x3 eval).
            return None
        return Verdict("ask", f"cannot tell where '{target}' points before it runs", "hook:paths")
    if not call.sandboxed:
        # On the host, follow symlinks: a link inside the workspace may point out of it.
        path = str(Path(path).resolve())
    if not _inside(path, call.writable_roots):
        where = ", ".join(call.writable_roots)
        return Verdict("deny", f"writes to {target} (outside {where})", "hook:paths")
    return None


def _looks_like_path(word: str) -> bool:
    return bool(word) and not word.startswith(("http://", "https://")) and "=" not in word


def _is_secret(word: str, cwd: str, call: ToolCall, policy: Policy) -> bool:
    path = _resolve(word, cwd)
    if path is None or not _inside(path, [call.command_cwd]):
        return False
    rel = posixpath.relpath(path, call.command_cwd)
    return policy.read_denied(rel)


# --- network -------------------------------------------------------------------------

_URL_HOST = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^@/\s'\"]*@)?([^/:\s'\"?#]+)")
_DOWNLOADERS = {"curl", "wget", "http", "https"}  # http/https: HTTPie
# Options of curl and wget whose next word is a value, not a host: `-o out.txt`.
_VALUE_OPTIONS = {
    "-o", "--output", "-O", "--output-document", "-d", "--data", "-H", "--header",
    "-X", "--request", "-u", "--user", "-A", "--user-agent", "-e", "--referer",
    "-T", "--upload-file", "-F", "--form", "-w", "--write-out", "-m", "--max-time",
    "--connect-timeout", "-P", "--directory-prefix", "-b", "--cookie", "-c",
}  # fmt: skip


def network_guard(policy: Policy) -> PreHook:
    """Deny commands that name a host outside `[network] allowed_hosts`.

    Benchmark runs have no network at all, so curl would just fail with a DNS error.
    The hook turns that into a clear refusal in the log, and it is the only network
    rule when you run with --sandbox none or with network on (run-repo).
    """

    def hook(call: ToolCall) -> Verdict | None:
        if call.name != "bash":
            return None
        command = call.input.get("command", "")
        hosts = set(_URL_HOST.findall(command))
        try:
            segments = _segments(command)
        except ValueError:
            segments = []
        for words, _ in segments:
            if words and posixpath.basename(words[0]) in _DOWNLOADERS:
                # `curl example.com` works without a scheme; take bare host-like args.
                skip = False
                for word in words[1:]:
                    if skip or word.startswith("-"):
                        skip = word in _VALUE_OPTIONS
                        continue
                    if "://" not in word and "." in word:
                        hosts.add(word.split("/")[0].split(":")[0])
        blocked = sorted(h for h in hosts if not policy.host_allowed(h))
        if blocked:
            return Verdict(
                "deny", f"network access to {', '.join(blocked)} is not allowed", "hook:network"
            )
        return None

    return hook


# --- your own hooks ------------------------------------------------------------------


class CommandHook:
    """Run a user-configured command as a pre-tool hook (the Claude Code hook protocol,
    simplified). It runs on this machine, from the policy file's folder, with the
    same secret-free environment the agent's commands get."""

    def __init__(self, spec: CommandHookSpec, cwd: Path | None = None) -> None:
        self.spec = spec
        self.cwd = cwd
        self.name = f"hook:command({spec.command.split()[0]})"

    def __call__(self, call: ToolCall) -> Verdict | None:
        if self.spec.tools is not None and call.name not in self.spec.tools:
            return None
        payload = json.dumps(
            {"tool": call.name, "input": call.input, "workspace": str(call.repo_path)}
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_ENV_PREFIXES)}
        try:
            proc = subprocess.run(
                self.spec.command,
                shell=True,
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.spec.timeout_s,
                cwd=self.cwd,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return Verdict("deny", f"hook timed out after {self.spec.timeout_s}s", self.name)
        if proc.returncode == 2:
            return Verdict("deny", proc.stderr.strip() or "denied by hook", self.name)
        if proc.returncode != 0:
            # Fail closed: a guard that crashed has not checked anything.
            detail = proc.stderr.strip()[:200]
            return Verdict("deny", f"hook failed (exit {proc.returncode}): {detail}", self.name)
        return _parse_hook_stdout(proc.stdout, self.name)


def _parse_hook_stdout(stdout: str, source: str) -> Verdict | None:
    text = stdout.strip()
    if not text.startswith("{"):
        return None  # plain output, or none: no opinion
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return Verdict("deny", "hook printed invalid JSON", source)
    decision = data.get("decision")
    if decision not in ("allow", "ask", "deny"):
        return None
    return Verdict(decision, str(data.get("reason", "")), source)


# --- post-tool: redact secrets -------------------------------------------------------

# Shapes of common credentials. A false positive costs a few hidden characters; a
# miss sends a live key to a third-party API and into the transcript on disk.
_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),  # Anthropic
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{32,}"),  # OpenAI
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS access key id
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),  # GitHub tokens
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),  # Slack
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
]


def redact_secrets(call: ToolCall, output: ToolOutput) -> ToolOutput:
    text = output.text
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[REDACTED by miniagent]", text)
    if text == output.text:
        return output
    return ToolOutput(text, output.is_error)


def default_pre_hooks(policy: Policy) -> list[PreHook]:
    hooks: list[PreHook] = [floor_hook, path_guard(policy), network_guard(policy)]
    cwd = policy.source.parent if policy.source else None
    hooks += [CommandHook(spec, cwd) for spec in policy.hooks.pre_tool]
    return hooks


__all__ = [
    "CommandHook",
    "PostHook",
    "PreHook",
    "ToolCall",
    "default_pre_hooks",
    "floor_hook",
    "network_guard",
    "path_guard",
    "redact_secrets",
]
