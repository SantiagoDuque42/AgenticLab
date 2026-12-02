"""The eval runner: every task, N times, in parallel, graded and stored.

    miniagent eval --tags smoke --repeats 3 --parallel 2 --label baseline

One *eval* = one agent config run over a set of tasks, each task `repeats` times.
Each *run* gets its own fresh copy of the task repo and its own sandbox container,
exactly like `miniagent run`, so runs can't see or disturb each other and can go in
parallel. Each run is graded with the hidden tests and becomes one row in the
results store (harness/store.py) plus one transcript under runs/evals/<eval id>/.

Why repeat: the agent is not deterministic. The same config passes a task on one
run and fails it on the next, so one run per task measures luck as much as the
agent. With 3 runs you see a pass *rate* per task (0/3, 1/3, 2/3, 3/3), and a
flaky task looks different from a broken one.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from miniagent.agent.context import ContextConfig
from miniagent.agent.gate import ToolGate
from miniagent.agent.loop import MessagesClient, append_record, run_agent
from miniagent.agent.permissions import DEFAULT_POLICY_PATH, load_policy
from miniagent.agent.types import AgentConfig, RunResult, StopReason
from miniagent.harness.grade import grade
from miniagent.harness.store import EvalRow, RunRow, Store
from miniagent.harness.tasks import REPO_ROOT, RUNS_DIR, Task, prepare_workspace

# Why a run failed, from the run's stop reason. "tests_red" is the interesting one:
# the agent believed it was done, and the hidden tests disagreed.
FAILURE_BY_STOP = {
    StopReason.FINISHED: "tests_red",
    StopReason.STEP_LIMIT: "step_limit",
    StopReason.TIMEOUT: "timeout",
    StopReason.BUDGET: "budget",
    StopReason.ERROR: "error",
    StopReason.INTERRUPTED: "interrupted",
}


def classify(stop_reason: StopReason, passed: bool) -> str:
    """The hidden tests decide. A run that hit the step limit after fixing the bug
    still passed: the outcome is what counts, not how tidily the agent stopped."""
    return "passed" if passed else FAILURE_BY_STOP[stop_reason]


class EvalConfig(BaseModel):
    """What one eval varies. Two evals with the same config_hash on the same commit
    are repeats of the same experiment; change one field and it's a new arm."""

    label: str = "default"
    model: str
    effort: str | None = None
    tools: list[str] | None = None  # None = the agent's default tool set
    system_prompt: str | None = None  # None = the agent's default prompt
    context: ContextConfig = Field(default_factory=ContextConfig)
    max_cost_per_run: float | None = None
    sandbox: str = "docker"  # "docker" or "none"
    permissions: Path | None = None  # None = the policy that ships with miniagent

    def agent_config(self, task: Task) -> AgentConfig:
        extra: dict[str, Any] = {}
        if self.tools is not None:
            extra["tools"] = self.tools
        if self.system_prompt is not None:
            extra["system_prompt"] = self.system_prompt
        return AgentConfig(
            model=self.model,
            effort=self.effort,
            max_steps=task.max_steps,
            timeout_s=task.timeout_s,
            share_python_env=True,  # task repos use miniagent's env (numpy etc.)
            context=self.context,
            max_cost_usd=self.max_cost_per_run,
            **extra,
        )

    def config_hash(self) -> str:
        """Hash of everything that changes agent behaviour: all fields except the
        label, plus the resolved system prompt and policy file contents (a path alone
        would hide an edit to the file)."""
        data = self.model_dump(mode="json", exclude={"label", "permissions"})
        # The default prompt depends on the tool set (agent/types.py), so resolve it
        # with this config's tools.
        tools = {"tools": self.tools} if self.tools is not None else {}
        data["system_prompt"] = AgentConfig(
            model="x", system_prompt=self.system_prompt, **tools
        ).resolved_system_prompt
        policy = self.permissions or DEFAULT_POLICY_PATH
        data["policy"] = hashlib.sha256(Path(policy).read_bytes()).hexdigest()
        blob = json.dumps(data, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:10]


def git_state(root: Path = REPO_ROOT) -> tuple[str, bool]:
    """(short commit, dirty) of AgenticLab itself. Read-only git calls on miniagent's
    own repo: never on a target repo. 'Dirty' only looks at code that changes agent
    behaviour, so an edited README doesn't mark an eval as unreproducible."""

    def git(*args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else ""

    commit = git("rev-parse", "--short=10", "HEAD") or "unknown"
    dirty = bool(git("status", "--porcelain", "--", "src", "tasks", "docker"))
    return commit, dirty


ClientFactory = Callable[[], MessagesClient]
SandboxFactory = Callable[[Path], contextlib.AbstractContextManager[Any]]


def docker_sandbox(workspace: Path) -> contextlib.AbstractContextManager[Any]:
    from miniagent.sandbox import DockerSandbox

    # Benchmark runs are offline, as in `miniagent run`.
    return DockerSandbox(workspace, network=False)


@contextlib.contextmanager
def no_sandbox(workspace: Path) -> Iterator[None]:
    yield None


def run_one(
    task: Task,
    cfg: EvalConfig,
    repeat: int,
    transcript: Path,
    *,
    eval_id: str = "",
    client_factory: ClientFactory | None = None,
    sandbox_factory: SandboxFactory | None = None,
    should_stop: Callable[[], bool] | None = None,
    keep_workspace: bool = False,
) -> RunRow:
    """One graded run in a fresh workspace and its own sandbox. Never raises: a crash
    in the harness becomes a row with failure="crash", so one bad run can't take
    down a 30-run eval."""
    if sandbox_factory is None:
        sandbox_factory = docker_sandbox if cfg.sandbox == "docker" else no_sandbox
    workdir = Path(tempfile.mkdtemp(prefix="miniagent-eval-"))
    try:
        repo = prepare_workspace(task, workdir)
        # A fresh gate per run: it collects that run's permission events. "ask" rules
        # mean deny, since nobody is at the terminal for 30 parallel runs.
        gate = ToolGate.from_policy(load_policy(cfg.permissions))
        with sandbox_factory(repo) as box:
            result = run_agent(
                task.id,
                task.prompt,
                repo,
                cfg.agent_config(task),
                client=client_factory() if client_factory else None,
                transcript_path=transcript,
                sandbox=box,
                gate=gate,
                should_stop=should_stop,
            )
        if result.stop_reason == StopReason.INTERRUPTED:
            passed, metrics, output = False, {}, "not graded: interrupted"
        else:
            # On the host, after the container is gone, as in `miniagent run`.
            graded = grade(task, repo)
            passed, metrics, output = graded.passed, graded.metrics, graded.output
        failure = classify(result.stop_reason, passed)
        # The grade goes into the transcript too, so a trace exported from it later
        # carries the outcome (observability/traces.py).
        append_record(
            transcript,
            {
                "event": "grade",
                "eval_id": eval_id,
                "repeat": repeat,
                "label": cfg.label,
                "passed": passed,
                "failure": failure,
                "metrics": metrics,
                "output": output[-4000:],
            },
        )
        return _row(task.id, repeat, result, passed, failure, metrics, transcript)
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        return RunRow(
            task_id=task.id,
            repeat=repeat,
            passed=False,
            failure="crash",
            stop_reason="crash",
            summary=f"{type(exc).__name__}: {exc}",
            transcript=str(transcript) if transcript.exists() else None,
        )
    finally:
        if not keep_workspace:
            shutil.rmtree(workdir, ignore_errors=True)


def _row(
    task_id: str,
    repeat: int,
    r: RunResult,
    passed: bool,
    failure: str,
    metrics: dict[str, float],
    transcript: Path,
) -> RunRow:
    return RunRow(
        task_id=task_id,
        repeat=repeat,
        passed=passed,
        failure=failure,
        stop_reason=str(r.stop_reason),
        steps=r.steps,
        input_tokens=r.input_tokens,
        cache_read_tokens=r.cache_read_tokens,
        cache_write_tokens=r.cache_write_tokens,
        output_tokens=r.output_tokens,
        cost_usd=r.cost_usd,
        wall_time_s=r.wall_time_s,
        denied_calls=r.denied_calls,
        metrics=metrics,
        summary=r.summary[:2000],
        transcript=str(transcript),
    )


@dataclass
class EvalOutcome:
    eval: EvalRow
    runs: list[RunRow] = field(default_factory=list)
    skipped: int = 0  # jobs never started: cost cap reached or Ctrl+C
    stopped_by: str = ""  # "", "cost cap" or "interrupted"

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd or 0.0 for r in self.runs)


def new_eval_id(label: str, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in label)[:40]
    return f"{now:%Y%m%dT%H%M%SZ}-{safe}"


def run_eval(
    tasks: list[Task],
    cfg: EvalConfig,
    store: Store,
    *,
    repeats: int = 3,
    parallel: int = 2,
    max_total_cost: float | None = None,
    dry_run: bool = False,
    client_factory: ClientFactory | None = None,
    sandbox_factory: SandboxFactory | None = None,
    runs_dir: Path = RUNS_DIR,
    on_run_done: Callable[[RunRow, int, int], None] | None = None,
) -> EvalOutcome:
    """Run every task `repeats` times with `parallel` runs at a time.

    `max_total_cost` caps the whole eval: once finished runs have cost that much, no
    new run starts (runs already going finish, so the total can go a little over).
    """
    commit, dirty = git_state()
    ev = EvalRow(
        id=new_eval_id(cfg.label),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        label=cfg.label,
        git_commit=commit,
        git_dirty=dirty,
        config_hash=cfg.config_hash(),
        config=cfg.model_dump(mode="json"),
        model=cfg.model,
        repeats=repeats,
        task_ids=[t.id for t in tasks],
        dry_run=dry_run,
    )
    store.add_eval(ev)
    outcome = EvalOutcome(ev)
    out_dir = runs_dir / "evals" / ev.id

    # Round-robin order (every task once, then every task again...): if the cost cap
    # stops the eval early, each task still got about the same number of runs.
    jobs = [(task, r) for r in range(repeats) for task in tasks]
    total = len(jobs)
    stop = threading.Event()

    def submit(pool: ThreadPoolExecutor, task: Task, r: int) -> Future[RunRow]:
        return pool.submit(
            run_one,
            task,
            cfg,
            r,
            out_dir / f"{task.id}-r{r}.jsonl",
            eval_id=ev.id,
            client_factory=client_factory,
            sandbox_factory=sandbox_factory,
            should_stop=stop.is_set,
        )

    # Threads, not processes: a run spends its time waiting on the API and on
    # docker exec, not on Python bytecode, so the GIL doesn't matter, and run_agent
    # is a pure function with no globals, so runs don't share state.
    pool = ThreadPoolExecutor(max_workers=max(1, parallel))
    pending: set[Future[RunRow]] = set()
    queue = list(jobs)
    try:
        while queue or pending:
            capped = max_total_cost is not None and outcome.cost_usd >= max_total_cost
            if capped and queue:
                outcome.stopped_by = "cost cap"
                outcome.skipped += len(queue)
                queue.clear()
            while queue and len(pending) < parallel:
                pending.add(submit(pool, *queue.pop(0)))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                row = fut.result()  # run_one never raises
                store.add_run(ev.id, row)  # main thread only: one sqlite connection
                outcome.runs.append(row)
                if on_run_done:
                    on_run_done(row, len(outcome.runs), total)
    except KeyboardInterrupt:
        # Ctrl+C reaches only this thread. Tell running agents to stop at their next
        # step (they exit cleanly and stop their containers), start nothing new.
        stop.set()
        outcome.stopped_by = "interrupted"
        outcome.skipped += len(queue)
        for fut in pending:
            row = fut.result()
            store.add_run(ev.id, row)
            outcome.runs.append(row)
    finally:
        pool.shutdown(wait=True)
        store.finish_eval(ev.id, datetime.now(UTC).isoformat(timespec="seconds"))
    return outcome


def estimate_cost(store: Store, tasks: list[Task], model: str, repeats: int) -> float | None:
    """Expected cost from past runs of the same tasks on the same model. None if any
    task has never run on this model: better no number than a made-up one."""
    history = store.mean_cost_by_task(model)
    if any(t.id not in history for t in tasks):
        return None
    return sum(history[t.id] for t in tasks) * repeats
