# Stage 5, part 1: evals and observability, walkthrough

Until now, `miniagent run` gave you one PASS or FAIL. That tells you the agent *can*
do a task, not how often, at what cost, or whether yesterday's change made it better.
This PR adds the measuring half of the project:

- `miniagent eval` runs a set of tasks N times each, in parallel, grades every run,
  and stores the results in SQLite, tagged with the git commit and a config hash;
- `report`, `history` and `compare` turn those rows into pass rates with confidence
  intervals, pass@k and pass^k, cost per solved task and failure types;
- every run's transcript can become an OpenTelemetry trace, viewed in a self-hosted
  Arize Phoenix (one Docker container, free);
- `miniagent trace` prints a run as a timeline, the fast way to see why it failed;
- a `run-bench` label on a PR runs a 5-task smoke benchmark in CI and fails the PR if
  the pass rate drops.

Everything except `eval` itself is free, and even `eval` has a free mode:

```bash
uv run miniagent eval --dry-run --tags smoke --repeats 2    # fake model, $0, all FAIL
uv run miniagent report --failures
uv run miniagent history --all
uv run miniagent trace runs/evals/<eval id>/fix-off-by-one-r0.jsonl
```

The real thing, on Haiku (about $0.01 per run, so about $0.15 here):

```bash
uv run --env-file .env miniagent eval --tags smoke --repeats 3 \
    --model claude-haiku-5-5 --label baseline
```

New files:

| file | what it is |
|---|---|
| `src/miniagent/harness/runner.py` | runs (task, repeat) jobs in parallel, grades them, classifies failures |
| `src/miniagent/harness/store.py` | the SQLite results store: `evals` and `runs` tables |
| `src/miniagent/harness/report.py` | the numbers: pass rate, Wilson interval, pass@k, pass^k, compare |
| `src/miniagent/observability/traces.py` | transcript -> OpenTelemetry spans; the text timeline |
| `src/miniagent/agent/fake.py` | the scripted fake model (tests and `--dry-run`) |
| `src/miniagent/cli_eval.py` | `eval`, `report`, `history`, `compare`, `trace`, `export-traces` |
| `docker/observability/compose.yaml` | Phoenix, self-hosted |
| `.github/workflows/bench.yml` | the `run-bench` CI gate |
| `evals/baselines/README.md` | how to create the baseline the gate compares against |

Changed: `loop.py` (timings in the transcript, a `should_stop` hook), five
`task.yaml` files (a `smoke` tag), `pyproject.toml` (OpenTelemetry).

---

## 1. What an eval is

```
eval   = one config  x  a set of tasks  x  N repeats
run    = one (task, repeat): fresh repo copy, own container, graded, one DB row
```

`EvalConfig` (`runner.py`) holds what you vary between evals: model, effort, tools,
system prompt, context settings, per-run cost cap, sandbox, permission policy. Plus
a `label`, your name for it ("baseline", "no-edit-tool"). Each run turns it into the
`AgentConfig` the loop already knows, with the task's own step and time limits.

**Why repeat every task.** The agent is not deterministic: same config, same task,
different runs, different outcomes. Haiku passed cmapss-rul-target once (test RMSE
18.6 against a bar of 19); nothing says it would pass every time. One run per task measures luck
as much as the agent. Three runs give a rate per task (0/3 to 3/3), and a flaky task
(1/3) looks different from a broken one (0/3). Three is the plan's number: enough to
see flakiness, cheap enough at about $0.15 for the smoke set.

**Round-robin order.** Jobs are queued as "every task once, then every task again",
not "task A three times, then task B". If the cost cap stops the eval half way,
every task has about the same number of runs, instead of some tasks having all
their runs and others none.

**Parallel with threads, not processes.** A run spends nearly all its time waiting:
on the API, on `docker exec`, on pytest. Python's GIL only matters for code that
computes, so threads are enough, and they're simpler than processes (no pickling,
one results store). This only works because of a Stage 1 decision: `run_agent` is a
pure function with no globals. Each run gets its own workspace, its own
`ToolGate` (it collects that run's permission events) and its own container
(`DockerSandbox` names are random). The image is built once before the pool starts,
so parallel runs don't race to build it. `--parallel 2` is the default because your
PC is older: each container may use 2 CPUs and 2 GB.

**Only the main thread writes to SQLite.** Workers return a `RunRow`; the main
thread waits on them (`wait(FIRST_COMPLETED)`) and writes each row as it arrives.
One connection, no locking questions, and results are saved as they come in, so a
crash at run 14 keeps runs 1 to 13.

**A crash is a result, not an exception.** `run_one` catches everything and returns
a row with `failure="crash"` and the error in `summary`. One broken container
can't take down a 30-run eval, and a crash shows up in the failure counts where you
will see it.

**Two cost guards.** `--max-cost` (from Stage 3) stops one run. The new
`--max-total-cost` (default $1) stops the eval: once finished runs have cost that
much, no new run starts. Runs already going finish, so you can go over by up to
`parallel` runs. Before starting, `eval` prints an expected cost from your past
runs of the same tasks on the same model (`estimate_cost`), or "unknown" if any
task has no history. A made-up number would be worse than none.

**Ctrl+C.** A signal only reaches the main thread; the workers never see it. So the
runner sets a `threading.Event`, and the loop checks it before every step
(`should_stop`, new in `run_agent`). Each running agent stops at its next step,
returns INTERRUPTED, and its container is removed by its own `with` block. Without
this, Ctrl+C would leave containers running `sleep infinity`.

## 2. Why a run failed

The hidden tests decide pass or fail. The stop reason explains a failure:

| failure | meaning | what to look at |
|---|---|---|
| `tests_red` | the agent said it was done; hidden tests disagree | the diff, the hidden test output in the `grade` record |
| `step_limit` | ran out of steps | is it looping? (`miniagent trace`) |
| `timeout` | ran out of wall time | slow tests, or a hung command |
| `budget` | hit `--max-cost` | context growth, compaction settings |
| `error` | API error, or the model stopped on max_tokens | `summary` |
| `crash` | the harness itself failed | `summary` has the exception |
| `interrupted` | Ctrl+C | nothing: not graded |

A run that hit the step limit *after* fixing the bug counts as passed (`classify`).
The outcome is what you'd ship; how tidily the agent stopped is a separate question
you can see in `steps`.

Failure types matter because a change can improve the agent without moving the pass
rate: turning `step_limit` failures into `tests_red` means the agent now finishes,
and is wrong in a way you can read.

## 3. The results store

`runs/results.db` (gitignored), two tables (`store.py` has the schema with comments):

- `evals`: one row per `miniagent eval`: id, time, label, **git commit**, **dirty
  flag**, **config hash**, the full config as JSON, model, repeats, task list.
- `runs`: one row per run: pass, failure type, stop reason, steps, all four token
  counts, cost, wall time, denied tool calls, metrics (e.g. `test_rmse`), summary,
  transcript path.

**Why SQLite.** The questions you'll ask are queries: "pass rate per task for the
last 5 Haiku evals", "mean cost of cmapss-rul-target since commit X". SQLite answers
them with no server, it's in the Python standard library, and you can open the file
in any SQL tool (`sqlite3 runs/results.db`). The JSONL transcripts stay the detailed
record; the database is the index over them. A folder of JSON files would need a
loader for every question; Postgres or MLflow would need a server for 5 hours a
week of work.

**Commit, dirty flag and config hash** are the experiment-tracking part, the same
idea as tagging an ML training run with its code version and hyperparameters:

- `git_commit` is AgenticLab's own commit (read-only `git rev-parse` on miniagent's
  repo, never on a target repo);
- `git_dirty` is true if `src/`, `tasks/` or `docker/` had uncommitted changes.
  A README edit doesn't count, since it can't change behaviour. A dirty eval can't be
  reproduced exactly, and `history` marks it with `*`;
- `config_hash` hashes every field that changes behaviour, but not the label. It
  includes the *resolved* system prompt (the default if you didn't set one) and the
  *contents* of the permission policy file, because a path alone would hide an edit
  to the file. Same commit + same hash = repeats of one experiment, which you can
  pool.

## 4. The numbers

`report.py`, all from the rows:

**Pass rate** = passed runs / runs. The headline.

**95% interval (Wilson).** How much of the pass rate could be luck. With 15 runs and
9 passes, the rate is 60% but the interval is about 36% to 81%. If a change takes
you from 60% to 67%, the intervals overlap almost completely and you have learned
nothing yet. I used the Wilson interval, not "rate ± 2 standard errors", because the
simple one breaks at small n and near 0% or 100%: at 5/5 it says 100% ± 0, which is
false confidence, and near 0 it goes below zero. `compare` prints a note when the two
intervals overlap.

**pass@k and pass^k** (k = repeats per task):
- pass@k: share of tasks solved in *at least one* of k runs. "Can it do it at all."
- pass^k: share of tasks solved in *all* k runs. "Can I leave it alone with this."

They split apart on flaky tasks. Three tasks with results PPP, PFF, FFF have pass
rate 44%, pass@3 67%, pass^3 33%. An agent you'd run unattended (the orchestrator
in Stage 6) needs pass^k, and it falls fast as k grows if tasks are flaky. Retrying
until success turns pass@k into reality, at k times the cost.

**Cost per pass** = total cost / passed runs. The number to compare models on: a
cheaper model that passes half as often can cost more per solved task.

## 5. Comparing two evals, and the regression rule

```bash
uv run miniagent compare baseline-id latest
uv run miniagent compare evals/baselines/smoke.json latest --fail-on-regression
```

Each side is an eval id (or a unique prefix, or `latest` / `previous`) or a baseline
JSON file. Only tasks both sides ran are compared; tasks on one side only are listed
but left out of both pass rates, so adding a task to the suite can't look like a
regression.

**The regression rule:** the candidate's pass rate fell by more than `--tolerance`
(default 0.2). Why not zero: with 5 tasks run once each, one unlucky run moves the
rate by 0.2, so a zero tolerance would fail PRs that changed nothing. 0.2 means
"one flake is forgiven, two failures are not". It's a crude rule; the honest version
is a statistical test with enough repeats to power it, which costs money every PR.
For a smoke gate whose job is catching "I broke the agent", crude is right. Real
experiments use `compare` with 3+ repeats and read the intervals.

`compare` also lists tasks that **never pass now** (passed at least once before)
and tasks that **pass now** (never passed before). A broken task is the clearest
regression signal there is, whatever the overall rate says.

## 6. The CI gate (`.github/workflows/bench.yml`)

Add the `run-bench` label to a PR: GitHub Actions runs the 5 `smoke` tasks once each
on Haiku, then compares against `evals/baselines/smoke.json` and fails if the pass
rate dropped more than 0.2. The job summary shows both tables, and the transcripts
and results DB are uploaded as an artifact, so you can `miniagent trace` a failed
CI run on your machine.

Choices, and why:
- **Only on the label, not on every push.** Each run costs money. To rerun, remove
  and re-add the label. Normal CI (`ci.yml`) stays free and makes no API calls.
- **Smoke set = the 5 short tasks.** `cmapss-rul-target` (up to 50 steps) is left
  out: it's an experiment, not a smoke test.
- **Hard cap $0.50 per CI run** (`--max-total-cost`), although one run is about
  $0.05.
- **Needs the `ANTHROPIC_API_KEY` repository secret.** GitHub never gives secrets to
  PRs from forks, so a stranger's PR can't spend your key.
- **No baseline yet**, so the gate reports but can't fail until you create one
  (`evals/baselines/README.md`, about $0.15).

## 7. Traces: the transcript is the record, OpenTelemetry is a view

![A dry-run trace in Phoenix](images/phoenix-trace-dry-run.png)

The plan asked for OpenTelemetry traces in a self-hosted backend. The usual way is
to call the OpenTelemetry API inside the loop: start a span before each model call,
end it after. I didn't. The loop still only writes its JSONL transcript (now with
timings), and `observability/traces.py` turns a *finished* transcript into a trace:

- **One record, many views.** The transcript is the single source of truth. The
  trace in Phoenix, the `miniagent trace` timeline, the results row, and `audit`
  from Stage 4 are all views of it. Nothing can be in the trace that isn't in the
  transcript.
- **The backend can't hurt a run.** Phoenix down, slow, or not installed: runs don't
  notice. With in-loop tracing, a misconfigured exporter is a new way for a run to
  fail or hang.
- **Re-exportable.** Old runs can go to a new backend later, e.g. Langfuse if you try
  it. Even pre-Stage 5 transcripts export: they have no timings, so the run's wall
  time is spread evenly over the steps and the root span is marked
  `miniagent.timing=approx`.
- **The loop stays free of observability code**, the Stage 1 rule again.

The cost: traces appear when a run ends, not while it runs. For runs of a few
minutes that's fine. A long-lived agent service would want live spans, and the
span-building code here would move into the loop almost unchanged.

**Timings added to the transcript** (`loop.py`): every record gets `ts` (Unix
seconds); step records get `started_at`, `model_s` (how long the API call took) and
`tool_durations_s`, one per tool result. That last one is a separate list on
purpose: the `tool_results` dicts are sent to the API exactly as they are, and an
extra key there would be sent too.

**The span tree of one run:**

```
invoke_agent fix-off-by-one     AGENT   whole run: outcome, cost, eval id, metrics
  step 1                        CHAIN
    chat claude-haiku-5-5       LLM     tokens (incl. cache read/write), stop reason, reply
    execute_tool read_file      TOOL    input, output; ERROR status if the tool failed
  step 2 ...
  context compact               CHAIN   when the history was summarized
```

Permission denials are span *events* on the step, not spans: they're moments, not
work with a duration. The run's grade (`miniagent.passed`, `miniagent.failure`,
`miniagent.metric.test_rmse`) is on the root span, because the runner now appends a
`grade` record to the transcript after grading. In Phoenix you can filter traces by
those attributes, e.g. all failed runs of one eval.

**Two attribute vocabularies on one span.** `gen_ai.*` is the OpenTelemetry GenAI
semantic convention: the vendor-neutral standard, what Datadog, Honeycomb or Grafana
will read. `openinference.span.kind`, `llm.token_count.*`, `input.value` and
`output.value` are OpenInference, which is what Phoenix uses to draw LLM and tool
spans with token counts. Attributes are just key-value pairs, so a span can carry
both, and any backend picks what it understands. The GenAI conventions are still
marked experimental, which is one more reason not to depend on only one vocabulary.

**Why Phoenix and not Langfuse.** Both are open source and self-hostable. Langfuse's
self-hosted setup needs Postgres, ClickHouse, Redis and S3-compatible storage: five
containers on an older PC. Phoenix is one container with its data in a volume.
Langfuse also takes OpenTelemetry (`/api/public/otel`), so switching later is a
different `--endpoint` and an auth header, not new code.

To use it:

```bash
docker compose -f docker/observability/compose.yaml up -d    # http://localhost:6006
uv run miniagent export-traces runs/evals/*/*.jsonl          # past runs
uv run --env-file .env miniagent eval --tags smoke --model claude-haiku-5-5 --otel  # live
```

The ports are bound to 127.0.0.1: traces contain your prompts and code. Exporting
the same transcript twice makes two traces, since trace ids are random.

I checked this against a real Phoenix server (the image above): spans arrive,
nesting is right, and Phoenix recognizes AGENT, LLM and TOOL spans and their token
counts.

## 8. Reading a failed run: `miniagent trace`

Phoenix is for browsing many runs. For one failed run, a timeline in the terminal is
faster. An illustrative example (a dry run prints the same shape for free):

```
task fix-off-by-one  model claude-haiku-5-5
[    0.0s] step 1  model 2.1s  context 3,210  out 85  -> tool_use
           ok  read_file(path='src/chunks.py') 0.0s  -> 1  def chunk(items: list, size: int) -> list[list]:
[    2.2s] step 2  model 3.4s  context 3,702  out 240  -> tool_use
           ok  edit_file(path='src/chunks.py', ...) 0.0s  -> Edited src/chunks.py
...
end: finished  steps 4  cost $0.0031  wall 9.8s
grade: FAIL (tests_red)
```

`miniagent report --failures` lists every failed run of an eval with the `trace`
command for it, ready to paste. Plan's "trace review to find why a task failed" is
this loop: report, pick a failure, trace it, read.

## 9. The fake model and `--dry-run`

The scripted fake client the tests used lived in `tests/`. It's now
`agent/fake.py`, for two users: the tests, and `eval --dry-run`, which runs the
whole pipeline (workspaces, sandbox, grading, store, report, traces) with a script
that lists the repo, runs the tests and stops. It never fixes anything, so every
task FAILs with `tests_red`; if you see anything else, the plumbing is broken. Use it
after changing the harness, or to fill Phoenix with something to look at, before
spending money. Dry-run evals are marked in the store and hidden from `history`
unless you pass `--all`.

The 19 new tests (`tests/test_evals.py`) use the same fake and `--sandbox none`, so
CI stays free: runner (parallel repeats, cost cap, crashes, failure types), store,
the maths (Wilson, pass@k vs pass^k, the regression rule), the span tree (nesting,
attributes, error status, old transcripts) and the CLI end to end.

## 10. Alternatives I didn't take

- **pytest as the eval runner** (the plan's first idea). Each task as a pytest test
  works for pass/fail but fights you on repeats, parallel runs with containers, cost
  caps and storing rich results. The hidden tests still run under pytest; the
  orchestration around them is ours.
- **MLflow for tracking.** It would give a UI for free, but needs a server and maps
  awkwardly onto "runs of an agent on tasks". SQLite plus `history` covers what you
  need now; exporting the table to MLflow later is a small script.
- **Inspect AI or promptfoo** as the eval framework. Good tools, but this project
  builds the harness to learn what's in it, the same reason the loop isn't the SDK's
  tool runner. They're worth reading in Stage 7, next to the Agent SDK.
- **LLM-as-judge.** Every current task has a test that decides; the plan says use a
  judge only where no test can. Not needed yet.

## 11. What's left in Stage 5

This PR is the machinery. The plan's remaining Stage 5 pieces, in the order I'd do
them:

1. **Your first experiment and write-up**, with the numbers (the plan calls it your
   best portfolio artifact). The cheapest good one is the Stage 2 question, edit
   tool versus whole-file writes:

   ```bash
   uv run --env-file .env miniagent eval --tags smoke --repeats 3 --model claude-haiku-5-5 \
       --label edit-tool
   uv run --env-file .env miniagent eval --tags smoke --repeats 3 --model claude-haiku-5-5 \
       --label write-only --tools bash,glob,grep,list_dir,read_file,run_tests,write_file
   uv run miniagent compare <edit-tool id> latest
   ```

   About $0.30 for both arms. Note the intervals before claiming a winner.

   Designed in full, with hypotheses and the exact commands, in
   [experiments/001-edit-tool-vs-write-only.md](experiments/001-edit-tool-vs-write-only.md).
2. **ProgPy tasks** (the plan's ~20-task set from NASA's library), which needs ProgPy
   and SciPy in the sandbox image.
3. **A dashboard over time** (pass rate, cost and failure types per commit). The
   data is all in `results.db` now.
4. **A SWE-bench Verified slice** (10 to 20 tasks), once the harness is stable.

**Your turn**, the small change that proves you've got it: give `miniagent report` a
`--task` option that shows only one task's runs. It touches `cli_eval.py` only, and
`test_cli_dry_run_eval_report_compare` shows how to test it for free.
