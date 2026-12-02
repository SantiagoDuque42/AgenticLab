# Refinement log

Every change to the agent, the harness or the benchmark tasks goes here, even the
small ones. It records how miniagent got to where it is: what was fixed, what
showed the problem, and which earlier results the change makes incomparable.

Git history already records *what* changed. This log is for *why*, and for
whether a number from before the change can still be compared with one from after.

**How to add an entry** (newest first, one bullet per fix):

```
- **<area>: <what changed>.** Why: <the evidence: a failed run, a test, a
  measurement>. Comparability: <none | config hash changes | task changed, so
  results for <task> before this aren't comparable>. (PR #n)
```

Areas: `agent` (loop, prompt, tools, context), `harness` (eval, grading, reports),
`task` (a benchmark task, its repo, hidden tests or data), `safety` (sandbox,
permissions, git rules), `infra` (CI, Docker, packaging).

---

## 2026-12-02

`progpy-uav-battery-fleet-eod` first Haiku eval (`20261202T125610Z-fleet-x3`): 2/3.
r1 passed 12/12 in 11 min; r2 passed 11/12 but hit the 30-min limit (graded on
what it left); r0 timed out at 0/12.

- **agent: a one-time budget warning when a quarter of the run's time or steps is
  left.** The loop appends a note to the tool results: minutes and steps left,
  only repo files are graded, put the best working version there now. Why: the r0
  transcript shows it was on the right track: it fitted each pack's ageing from
  its history and had a prototype at 10/12 within 60 s on validation by step 26.
  But it worked only in /tmp scripts and spent ~20 min in `sleep` waiting for slow
  ProgPy fits. It timed out before writing anything into `batt/predict.py`, so the
  graded code was still the 663 s baseline. The model can't see the clock or the
  step counter, so it had no way to know it had to stop exploring. Kept the task's
  30-min limit: r1 shows a fast approach fits easily. Comparability: changes what
  the model sees late in long runs; pass rates of runs that got near their time or
  step limit before this aren't comparable. Short runs (smoke set) never see it.
  Config hash unchanged. (PR #17)

ProgPy rerun after PR #15 (`20261202T120101Z-progpy-x3`, Haiku): 6/6 passed.
`progpy-ema-model` 3/3 (no refusals this time, all with the right units);
`progpy-uav-battery-eod` 3/3 at MAE 21 to 23 s, better than the reference (30 s).

- **task: new `progpy-uav-battery-fleet-eod` (tag `hard`), a harder version of the
  battery task.** Live telemetry now stops 1 to 3 minutes after power-on, when
  operators decide whether to continue the mission. That's too early to identify
  ageing from the flight alone: the easy task's approach (fit capacity, resistance
  and launch charge on the flight) gets 0/12 hidden flights within 60 s. Each pack
  has two earlier full flights in a fleet database (`data/packs/`), and packs age
  slightly per flight. The reference fits ageing on the history, extrapolates one
  flight of drift and fits only the launch charge live: 12/12. Bar: 10 of 12 within
  60 s, under 10 s per prediction. The bar counts flights within 60 s instead of
  using the mean because, with a low launch charge, a climb can pull the voltage
  under 3.0 V briefly, so end of discharge jumps ~500 s across a 1 % change in
  charge. Why: Haiku passed the original battery task 4/4 across two evals and beat
  the reference, so it no longer separates models. The original stays as a cheap
  regression check. Comparability: new task, no earlier results. (PR #16)

ProgPy 3-repeat eval (`20261202T082720Z-progpy-x3`, Haiku; `progpy-ema-model` 1/3):

- **safety: in the Docker sandbox, a shell write whose directory the path guard
  can't resolve is no longer asked about.** The transcripts showed the blocked
  command in both failed runs: `cd /repo 2>/dev/null || cd "$(pwd)"; cat >
  ema_health/models/__init__.py <<'EOF' ...`. The `$(...)` makes the guard lose
  track of the directory, so every relative write after it became "ask", then
  "deny" in an unattended run. In the container that check adds nothing: the root
  filesystem is read-only and only the workspace and /tmp are writable, so the
  write can't land anywhere else. Targets with a `.git` component are still
  checked, and on the host (`--sandbox none`) the ask stays. Why: the safety check
  was too strict for sandboxed runs, and it caused both `progpy-ema-model`
  failures in `20261202T082720Z-progpy-x3`. Comparability: changes which calls
  are allowed in sandboxed runs, so pass rates on any task where this denial
  happened before aren't comparable; config hash unchanged. (PR #15)
- **safety: an unattended "can't tell where this shell command writes" refusal
  now points to the file tools.** When every reason for an ask comes from the
  shell path guard, the denial message adds that `write_file`/`edit_file` are the
  intended way to write a file inside the workspace. Why: in 2 of the 3
  `progpy-ema-model` runs, a shell command writing the one-line export in
  `ema_health/models/__init__.py` was refused, and Haiku, reading "needs a
  person's approval", treated it as a boundary: it left the export undone, said
  so in its summary, and failed the hidden tests on that alone in run r2. Run r0
  also converted the wear coefficient wrongly (5e-5 instead of 0.05 per J, it
  dropped the mm), which is a genuine agent mistake and stays a failure. The
  battery task passed 3/3 (MAE 26.6 s). Comparability: changes what the model
  sees after such a refusal, so `progpy-ema-model` pass rates from before this
  aren't comparable; config hash unchanged. (PR #15)

Experiment 001 (edit tool vs whole-file writes), PRs #12 and #14:

- **task: `rename-config-key` prompt now says the rename is internal.** Added
  "code that uses `Client`, and anything that reads the CLI's settings output,
  must see no change", and "make all code use `timeout_s`" became "make all code
  read the `timeout_s` key". Why: it failed 5 of 6 runs in Experiment 001, every
  time because the agent also renamed `Client.timeout` and the `timeout=` CLI
  label, which the hidden tests require to stay the same and the prompt never
  said. The fallback logic itself was right in all 6 runs. Comparability: results
  for `rename-config-key`, and smoke pass rates, from before this change aren't
  comparable. (PR #14)
- **harness: `compare` printed the per-run change wrongly.** The "change" column
  showed the absolute change as a percentage (5.3 -> 4.6 steps showed -67%; now
  -13%). Added `MetricDelta.relative` and a test. Found while reading Experiment
  001's output. Comparability: display only. (PR #14)
- **agent: the default system prompt only names tools the run has.** It said "use
  edit_file for existing files" even when `edit_file` was disabled. Now built by
  `default_system_prompt(tools)`. Why: a write-only run would be told to use a tool
  it doesn't have, two changes at once in an A/B. Comparability: the default tool
  set gets the same prompt word for word, so its config hash is unchanged; other
  tool sets hash differently. (PR #12)
- **agent: the `write_file` description no longer says "use edit_file instead"
  when `edit_file` is off.** Same reason as above. (PR #12)
- **harness: `compare` shows per-run steps, output tokens, cost and wall time**,
  with a 95% stratified-bootstrap interval on each change. Why: when both arms pass
  nearly everything, the pass rate can't tell them apart. (PR #12)
- **harness: new `miniagent tool-usage <eval>`**: calls, failures and argument size
  per tool, from transcripts. It showed `edit_file` never failed in Experiment 001,
  which disproved the hypothesis that edits cost steps through failures. (PR #12)
- **harness: baseline JSON files keep `output_tokens` and `wall_time_s`.** Without
  them, comparing against a baseline read those as 0. (PR #12)
- **result:** Experiment 001 written up in
  [experiments/001-edit-tool-vs-write-only.md](experiments/001-edit-tool-vs-write-only.md).
  No difference in pass rate, tokens or cost; write-only took 13% fewer steps.
  `edit_file` stays the default. Cost per smoke run on Haiku is about $0.0016, 6x
  below the estimate. (PR #14)

ProgPy tasks, PR #13:

- **task: new tasks `progpy-ema-model` and `progpy-uav-battery-eod`** (tag
  `progpy`). `progpy>=1.9,<2` added to the tasks dependency group and the Docker
  image; a sandbox test runs both tasks in the container.
- **task: EMA hidden-test reference fixed.** ProgPy samples the load at mid-step
  (t + dt/2) and steps while t < horizon; the first reference sampled at t, so
  trajectories differed by 20% in rod position. Fixed the reference and kept the
  tight 1e-6 tolerance.
- **task: EMA repo example made realistic.** Hydraulic filter contamination in the
  example lowered from 0.2 mg/L to 5 ug/L, so it clogs in about 270 h, not 7 h.
- **task: battery data generator fixed.** Takeoff current of 4.5 to 6 A and
  resistance up to 1.8x made some packs hit end of discharge at takeoff (about
  60 s). Narrowed to 3.5 to 4.5 A and 1.0 to 1.6x.
- **task: battery pass bar set at 60 s MAE** after measuring partial fits (182,
  485 and 669 s) against a full fit (14 s on validation, 30 s hidden).
- **result:** first Haiku run (eval `20261202T075148Z-progpy-first`): both tasks
  passed first try, $0.027 total, battery MAE 28.5 s. Judged genuine but too
  easy; harder variants proposed (battery telemetry cut at 1 to 3 min, no ageing
  doc, 40 s bar; EMA with parameter identification from rig logs), awaiting SD.

## Before 2026-12-02 (summary from merged PRs)

Recorded per PR, from git history, before this log existed. Details are in each
stage's walkthrough under `docs/`.

- 2026-12-01 **harness**: eval runner, SQLite results store, report/history/
  compare, OpenTelemetry traces, `run-bench` CI gate (PR #11).
- 2026-12-01 **safety**: permission policy (`permissions.toml`), pre-tool hooks,
  a gate on every tool call, `miniagent check` and `audit` (PR #10).
- 2026-12-01 **agent**: console shows context clears, compactions and context
  size; cost printed on Ctrl+C (PR #9).
- 2026-11-27 **agent**: context management: clearing old tool results,
  compaction, notes, cost budget (PR #8).
- 2026-11-27 **safety**: Docker sandbox: agent commands run in a container that
  only sees the workspace. Why: on 2026-11-24, both Sonnet and Haiku wrote
  `/tmp/exp.py` outside the workspace on `cmapss-rul-target` (PR #7).
- 2026-11-24 **task**: C-MAPSS MLOps tasks: RMSE target, debug a failed nightly
  run (PR #6).
- 2026-11-24 **safety**: refuse to start on native Windows, point to WSL. Why: the
  git shim and process-group kill are safety layers that would be weaker there
  (PR #5).
- 2026-11-24 **safety**: `run-repo` never touches the target repo's git; the
  agent's git is read-only (PR #4).
- 2026-11-24 **agent**: Stage 2 file and shell tools, `run-repo`, three new tasks
  (PR #3). Docs excluded from ruff so walkthrough snippets stay as written.
- 2026-11-24 **agent**: milestone 1 agent loop and tools (PR #2); project
  skeleton, toy task and CI (PR #1).
