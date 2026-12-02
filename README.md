# miniagent

A coding agent written from scratch in Python, with its own eval harness. It
uses the raw Anthropic Messages API and no agent framework. The plan is to grow
it into a multi-agent orchestrator later, and the benchmark will show whether
that beats a single agent.

## Quick start

Runs on Linux, macOS or WSL. On Windows, use WSL (`wsl --install -d Ubuntu`) and reach
your repos at `/mnt/c/...`; the CLI refuses to start on native Windows.

The agent's shell commands and tests run in a Docker container that only sees the
run's workspace (no network for benchmark tasks, no access to your home folder or
the held-out test data). It needs Docker running; the image builds itself on first
use. `--sandbox none` runs without it.

```bash
uv sync
cp .env.example .env              # add your ANTHROPIC_API_KEY and model names
uv run pytest -q                  # harness self-tests
uv run miniagent tasks            # list benchmark tasks
uv run --env-file .env miniagent run fix-off-by-one   # live run, costs a few cents

# Your own repo: the agent works on a copy. Your repo and its git are never touched;
# you get a changes.patch to review and apply yourself.
uv run --env-file .env miniagent run-repo ~/code/myproject "Fix the failing test in tests/test_api.py"
```

How the loop works and why each piece is built the way it is:
[docs/milestone-1-walkthrough.md](docs/milestone-1-walkthrough.md), then
[docs/stage-2-walkthrough.md](docs/stage-2-walkthrough.md). The real-world ML tasks
(C-MAPSS turbofan RUL: hit a metric target, debug a failed nightly run) are explained
in [docs/mlops-tasks-walkthrough.md](docs/mlops-tasks-walkthrough.md), the sandbox
in [docs/sandbox-walkthrough.md](docs/sandbox-walkthrough.md), permissions and hooks
in [docs/stage-4-permissions-walkthrough.md](docs/stage-4-permissions-walkthrough.md), and
evals and tracing in [docs/stage-5-evals-walkthrough.md](docs/stage-5-evals-walkthrough.md).
Every fix to the agent, harness or tasks, and why, is in
[docs/refinement-log.md](docs/refinement-log.md); experiments are in `docs/experiments/`.

## Layout

```
src/miniagent/
  agent/
    types.py     # AgentConfig, RunResult: the seams the orchestrator reuses
    loop.py      # the agent loop: model call, tool calls, repeat
    tools.py     # tool schemas + implementations
    permissions.py  # the permission policy: allow / ask / deny rules
    hooks.py     # pre-tool hooks (paths, network, your scripts), secret redaction
    gate.py      # every tool call passes here: hooks + policy -> run, ask or refuse
  permissions.toml  # the default policy (never read from the workspace)
    fake.py      # scripted fake model: free tests and `eval --dry-run`
  harness/
    tasks.py     # load tasks, copy a fresh repo per run
    grade.py     # add hidden tests to the final repo and run pytest
    metrics.py   # record_metric(): numbers like test RMSE, reported by hidden tests
    runner.py    # eval runner: tasks x repeats, in parallel, graded, cost-capped
    store.py     # SQLite results store (runs/results.db)
    report.py    # pass rate + 95% interval, pass@k, pass^k, cost per pass, compare
  observability/
    traces.py    # transcript -> OpenTelemetry trace (Phoenix); text timeline
  workspace.py   # run-repo workspaces: copy + baseline, changes.patch
  sandbox.py     # Docker sandbox: one container per run, only the workspace mounted
  cli.py         # `miniagent tasks | run | run-repo | grade | check | audit`
  cli_eval.py    # `miniagent eval | report | history | compare | trace | export-traces`
docker/Dockerfile  # the sandbox image (python, numpy, progpy, pytest, uv, read-only git)
docker/observability/compose.yaml  # self-hosted Arize Phoenix for traces
evals/baselines/   # what the `run-bench` CI gate compares a PR against
tasks/<id>/
  task.yaml      # prompt, limits, tags
  repo/          # starting code
  hidden_tests/  # never shown to the agent
  solution/      # reference fix, proves the task is passable
tasks/_shared/   # datasets several tasks use (C-MAPSS FD001), listed under `shared:`
runs/            # transcripts and results (gitignored)
```

## Context management and cost

Long runs stay inside a token budget: old tool outputs are cleared at 60K tokens of
context and the history is summarized at 120K. Every run prints its cost and cache hit
rate. Useful flags (on `run` and `run-repo`): `--clear-at`, `--compact-at`,
`--server-clear-at`, `--notes`, `--count-tokens api`, `--max-cost 0.25`. If the target
repo has an `AGENTS.md` or `CLAUDE.md`, it is added to the system prompt. See
[docs/stage-3-walkthrough.md](docs/stage-3-walkthrough.md).

## Permissions and hooks

Every tool call passes a gate before it runs: rules in `permissions.toml` (allow, ask
or deny per tool, file pattern and command) plus pre-tool hooks that catch writes
outside the workspace, URLs to hosts not on the allowlist, and reads of `.env` and key
files. The strictest answer wins. `run-repo` asks you at the terminal about calls marked
"ask"; benchmark runs deny them. Secrets in tool output are redacted before the model
sees them. Git writes are refused by a floor that no policy file can loosen.

```bash
uv run miniagent check bash "rm -rf ../other-repo"   # dry-run one call, free
uv run miniagent audit runs/*/*.jsonl               # replay past runs through the policy
uv run --env-file .env miniagent run-repo ~/code/x "..." --permissions my-policy.toml
```

See [docs/stage-4-permissions-walkthrough.md](docs/stage-4-permissions-walkthrough.md).

## Evals and observability

`miniagent eval` runs tasks several times each (agents aren't deterministic), in
parallel, one container per run, and stores every graded run in `runs/results.db`
with the git commit and a config hash. Reports show pass rate with a 95% interval,
pass@k and pass^k, cost per solved task and failure types. Every run's transcript can
be exported as an OpenTelemetry trace to a self-hosted Phoenix.

```bash
uv run miniagent eval --dry-run --tags smoke          # free: fake model, checks the plumbing
uv run --env-file .env miniagent eval --tags smoke --repeats 3 --model claude-haiku-5-5 --label baseline
uv run miniagent report --failures                    # free from here on
uv run miniagent history
uv run miniagent compare <base id> latest
uv run miniagent trace runs/evals/<id>/<task>-r0.jsonl
docker compose -f docker/observability/compose.yaml up -d && uv run miniagent export-traces runs/evals/*/*.jsonl
```

Label a PR `run-bench` to run the smoke set in CI against `evals/baselines/smoke.json`.
See [docs/stage-5-evals-walkthrough.md](docs/stage-5-evals-walkthrough.md).

## Milestones

1. Bare loop with `read_file`, `write_file`, `run_tests` that passes `fix-off-by-one`
2. Docker sandbox and better tools
3. OpenTelemetry tracing (Langfuse or Phoenix)
4. Harness v1: 10 tasks, runner, report
5. Context management and stopping
6. 20 tasks, A/B changes, smoke benchmark gate in CI
7. Code-search retrieval tool against plain grep
8. Portfolio write-up

Then: multi-agent orchestrator (planner, coders in parallel workspaces, reviewer).
