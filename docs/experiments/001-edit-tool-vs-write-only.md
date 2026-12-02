# Experiment 001: does a targeted edit tool beat whole-file writes?

Status: **run on 2026-12-02.** Everything above "Results" was written before any
run, on purpose (see "Why write the plan first"), and is left as it was, including
the cost estimate that turned out to be 6x too high.

## Question

miniagent has two ways to change a file:

- `edit_file`: replace one exact, unique snippet (`old_str` -> `new_str`);
- `write_file`: send the whole new file.

Coding agents (Claude Code, Aider, SWE-agent) all ship some form of targeted edit.
The usual argument: it's cheaper (the model writes a snippet, not the file) and
safer (it can't silently drop code it didn't mean to touch). The counter-argument:
exact-match edits fail when the model misremembers whitespace, and each failure
costs a step. **On our tasks, with Haiku, which way does it go?**

## Hypotheses (pre-registered)

- **H1 (primary): write-only uses more output tokens per run.** Arguments are
  output tokens, and output costs 5x input on Haiku. Expected size: modest, because
  the smoke-task files are short (20 to 80 lines); this would grow with file size.
- **H2: pass rates are about the same.** The smoke tasks are small; Haiku passes
  most of them either way, so the pass rate is probably at a ceiling and can't
  separate the arms. This is why the experiment looks at per-run numbers too.
- **H3: edit_file fails some of the time** (no match / not unique), costing extra
  steps, so the edit arm may *not* have fewer steps even if it has fewer tokens.

## Design

| | arm A: `edit-tool` (control) | arm B: `write-only` |
|---|---|---|
| tools | all 8 (default) | the default set minus `edit_file` |
| system prompt | default, "using edit_file for existing files" | default, "write the whole new version with write_file" |
| model | `claude-haiku-5-5` | same |
| tasks | the 5 `smoke` tasks | same |
| repeats | 3 per task (15 runs) | same |
| everything else | defaults: context management, sandbox, permissions, step limits | same |

**One variable.** Only the tool set changes, plus the one sentence of the prompt
that names the editing tool. Before this experiment the default prompt and the
`write_file` description both said "use edit_file", so arm B would have been told
to use a tool it didn't have: two changes at once (fewer tools *and* a
contradictory prompt). This PR makes both tool-aware; arm A's prompt is
byte-for-byte unchanged, so its config hash is the same as before.

**Same commit for both arms.** Run both from a clean checkout of the same commit,
so `history` shows the same commit and no `*` (dirty) marker on either.

**Round-robin order.** `miniagent eval` interleaves tasks (each task once, then
again...), so if the cost cap stops an arm early, every task still has about the
same number of runs.

**Cost.** About $0.15 per arm, $0.30 total. Each arm is capped at $0.25 with
`--max-total-cost`.

## How to run it (on your PC, WSL)

Docker running, `ANTHROPIC_API_KEY` in `.env`, on the merged `main`:

```bash
cd /mnt/c/AgenticSandbox/AgenticLab
git checkout main && git pull
uv sync && uv run pytest -q          # free: harness self-tests

# Arm A, control (~$0.15, ~5 min)
uv run --env-file .env miniagent eval --tags smoke --repeats 3 \
    --model claude-haiku-5-5 --max-total-cost 0.25 --label edit-tool

# Arm B, candidate (~$0.15, ~5 min)
uv run --env-file .env miniagent eval --tags smoke --repeats 3 \
    --model claude-haiku-5-5 --max-total-cost 0.25 --label write-only \
    --tools bash,glob,grep,list_dir,read_file,run_tests,write_file

# The analysis: all free, they only read results.db and the transcripts
uv run miniagent compare previous latest
uv run miniagent tool-usage previous
uv run miniagent tool-usage latest
uv run miniagent history
```

Paste the output of the last four commands into the project thread and Claude
fills in the sections below. To look into a surprising run:
`uv run miniagent report latest --failures`, then `uv run miniagent trace <path>`.

## How to read the numbers (decided before the runs)

- **Pass rate.** Claim a difference only if the two Wilson 95% intervals don't
  overlap (`compare` says so). With 15 runs per arm that needs a large gap, about
  50 points, so the likely outcome is "no detectable difference", which is H2.
- **Per-run numbers** (steps, output tokens, cost, wall time). `compare` now prints
  each arm's mean and a 95% bootstrap interval for the change. A change is "clear"
  when that interval excludes zero. Wall time depends on API latency at the time of
  the run, so it's reported but not used for conclusions.
- **Mechanism.** `tool-usage` shows how often `edit_file` failed in arm A and how
  many characters the model wrote per call into `edit_file` vs `write_file`. That
  explains *why* the token numbers moved (H1, H3).
- **Practical size.** A clear difference of a few hundred tokens per run is real but
  worth a fraction of a cent; say so instead of declaring a winner.

## Results

Eval ids: arm A `20261202T080400Z-edit-tool` (config `17cc8bdd7e`), arm B
`20261202T080849Z-write-only` (config `7fc98dbfd6`). Both on commit `f4f6c454dc`
with a clean tree. Total spend **$0.048** for 30 runs ($0.024 + $0.023), not the
$0.30 estimated: about $0.0016 per run.

| | edit-tool | write-only | change | 95% CI of change | verdict |
|---|---|---|---|---|---|
| pass rate | 12/15 (80%) | 13/15 (87%) | +7 pts | Wilson 55-93% vs 62-96% | overlap: no difference shown |
| pass^3 | 80% | 80% | 0 | | same |
| pass@3 | 80% | 100% | +20 pts | | one lucky run (see below) |
| steps / run | 5.3 | 4.6 | -13% | -1.1 to -0.2 | **clear** |
| output tokens / run | 1948 | 1946 | 0% | -174 to +166 | may be noise |
| cost / run | $0.0016 | $0.0016 | -4% | -$0.0002 to +$0.0001 | may be noise |
| cost / pass | $0.0020 | $0.0018 | -10% | | follows the pass rate |
| wall time / run | 15.1 s | 15.0 s | -1% | -1.7 to +1.2 s | not used (latency) |

Per task (passes, mean steps):

| task | edit-tool | write-only |
|---|---|---|
| add-parse-duration | 3/3, 5.0 | 3/3, 4.3 |
| cmapss-debug-failed-run | 3/3, 8.3 | 3/3, 7.0 |
| fix-discount-multi-file | 3/3, 4.0 | 3/3, 4.0 |
| fix-off-by-one | 3/3, 3.0 | 3/3, 3.0 |
| rename-config-key | 0/3, 6.0 | 1/3, 4.7 |

`cmapss-debug-failed-run` reached the same validation RMSE (24.95) and held-out
test RMSE (22.55) in all six runs.

Tool usage (`miniagent tool-usage`, 15 runs per arm; no tool call failed in
either arm):

| tool | edit-tool: calls/run | mean arg chars | write-only: calls/run | mean arg chars |
|---|---|---|---|---|
| bash | 2.3 | 238 | 2.7 | 410 |
| edit_file | 2.2 | 351 | - | - |
| write_file | 0.1 | 1094 | 1.2 | 588 |
| read_file | 1.1 | 64 | 0.3 | 66 |
| run_tests | 0.9 | 2 | 1.0 | 2 |
| list_dir | 0.7 | 13 | 0.2 | 13 |
| grep | 0.5 | 43 | 0.1 | 36 |
| glob | - | - | 0.1 | 28 |

## Discussion

**H1 (write-only uses more output tokens): not supported.** 1948 vs 1946 tokens
per run, an interval of about ±170 tokens around zero. On these tasks the files
are short (20 to 80 lines), so a whole-file write costs a few hundred tokens at
most, and most of a run's output is probably the model's own text: reasoning between calls
and a final summary of several paragraphs. The editing tool is a small share of
the output either way. H1 was a claim about large files; this suite can't test it.

**H2 (same pass rate): consistent with the data.** 80% vs 87%, and the whole gap
is one run of one task (`rename-config-key`, 0/3 vs 1/3). Four of five tasks are
at the ceiling in both arms. The pass@3 jump from 80% to 100% is the same single
run seen through a different lens: pass@k is very sensitive to one lucky run when
k is small, which is why pass^k is the one to trust for unattended use.

**H3 (edit_file costs extra steps): the steps difference is there, but the
predicted mechanism is wrong.** Write-only took 13% fewer steps (5.3 vs 4.6), and
the interval excludes zero. The gap comes from three tasks (`add-parse-duration`,
`cmapss-debug-failed-run`, `rename-config-key`), about one step each; on the two
simplest tasks the arms are identical. H3 predicted failed edits and retries.
`tool-usage` says **`edit_file` never failed** (0 errors in 33 calls). The extra
steps come from two other places:

- **More, smaller writes.** The edit arm made 2.2 `edit_file` calls per run (351
  chars each); the write arm made 1.2 `write_file` calls (588 chars each). A
  change touching three spots in one file is three edits, or one write.
- **Reading before editing.** The edit arm called `read_file` 1.1 times per run,
  the write arm 0.3. `edit_file` needs the exact text to replace, so the model
  reads first. The write arm looked at files with `bash` instead (2.7 calls per
  run, with longer commands, 410 vs 238 chars), often several files in one
  command, which is fewer steps for the same information.

So the edit tool's cost here isn't errors, it's granularity: it nudges the model
into more, smaller round trips. Two cautions still apply: steps was a secondary
metric among four compared, so one "clear" result at 95% can be chance; and a
bootstrap with 3 runs per task tends to give intervals that are too narrow. Fewer
steps did *not* turn into lower cost, because each step is cheap and mostly cached
input.

**The real finding is `rename-config-key`, and it's about the task, not the tool.**
It failed 5 of 6 runs, in both arms, always as `tests_red`: the agent said "the
test suite passes" and the hidden tests disagreed. The run summaries (stored in
`results.db`) show why. Every run got the hard part right: `load_config` maps the
legacy `timeout` key, and `timeout_s` wins when both are given. What failed was
*how far the rename went*:

| run | `Client` attribute | CLI output label | result |
|---|---|---|---|
| edit r0, r1, r2 | renamed to `timeout_s` | `timeout=` -> `timeout_s=` | FAIL |
| write r0, r2 | renamed to `timeout_s` | `timeout=` -> `timeout_s=` | FAIL |
| write r1 | kept `timeout` | kept `timeout=` | PASS |

The hidden tests check `Client().timeout == 30` and
`show_settings() == "timeout=30 retries=2"`: the *public interface* must not
change. The prompt says "Make all code use `timeout_s`", which reasonably reads as
renaming those too, and the agent even flagged the label change as a possible
breaking change in its summary. So the task partly measures whether the agent
guesses the unstated rule "internal rename only", which is noise for any
experiment that uses it. Options: state the rule in the prompt ("keep the
`Client.timeout` attribute and the CLI output unchanged"), or keep it as a
deliberate test of minimal changes, and say so in the task. Either way, the
visible test suite (one test) never exercised the interface, so the agent had
nothing to catch the mistake with.

## Threats to validity

- **Small n.** 15 runs per arm. Enough for "clear or not" on per-run means, not
  for small pass-rate differences.
- **Easy, short tasks.** Files are small, so whole-file writes are cheap. The
  result may not hold for 500-line files, where H1's effect should be much larger.
  A follow-up on `cmapss-rul-target` or a real repo (`run-repo`) would test that.
- **One model.** Haiku only. A stronger model may make fewer `edit_file` mistakes.
- **Arms run at different times.** API latency and load vary, which is why wall
  time isn't used for conclusions. Token counts and cost don't depend on it.
- **Prompt wording.** Arm B's prompt sentence is new wording, not tuned. A
  different phrasing could change B's behaviour.

## Conclusion

On small tasks with Haiku, the targeted edit tool buys nothing measurable: same
pass rate, same output tokens, same cost, no failed edits, and about one more step per run
because the model edits in smaller pieces. Keep
`edit_file` in the default tool set anyway: its expected payoff is on large files,
which this suite doesn't have, and removing it on this evidence would be reading
too much into a null result. Two follow-ups, both cheap now that a run costs about
$0.002:

1. **Edit vs write on large files** (H1 where it should show): the same two arms
   on tasks whose files are a few hundred lines, 5 repeats each.
2. **Rerun the smoke baseline.** Done after this write-up: SD chose to fix the
   `rename-config-key` prompt (it now says the rename is internal; see
   [the refinement log](../refinement-log.md)), so that task's earlier numbers no
   longer compare.

The estimate was 6x too high because it came from earlier runs on longer tasks;
`miniagent eval` will now estimate from these runs, since it prices from history.

---

## What changed in the harness for this experiment, and why

**Tool-aware default prompt** (`agent/types.py`). `AgentConfig.system_prompt` is
now `None` by default, and `resolved_system_prompt` builds the default from the
run's tool set via `default_system_prompt(tools)`. Why resolve it late, at run
time, instead of in a pydantic validator: `cli._config` sets `config.tools` after
the config is built, so a validator would have seen the default tools and written
the wrong prompt. With `edit_file` present the text is exactly the old one, so
earlier evals and the default config keep their config hash (a test pins this).
`EvalConfig.config_hash` resolves the prompt with the eval's tools, so the two
arms hash differently because their prompts differ, as they should.

**Tool-aware `write_file` description** (`agent/tools.py`). The schema said "For
small changes to an existing file, use edit_file instead." `tool_schemas()` now
swaps in a description without that sentence when `edit_file` isn't enabled. It's
a small table (`_DESCRIPTION_WITHOUT`) instead of an `if` inside the function, so
the next tool that names another tool is one line to add.

**Per-run efficiency in `compare`** (`harness/report.py`). When both arms pass
nearly everything, the pass rate can't tell them apart, and "arm B used 20% more
tokens" means nothing without a sense of noise. So `compare` now prints mean steps,
output tokens, cost and wall time per run, with a 95% interval for each change from
a **stratified bootstrap**: resample each task's runs with replacement 4000 times,
recompute the difference of means, take the middle 95%. Bootstrap because cost
isn't normally distributed (one long run makes a long tail), so a t-test's
assumptions don't hold. Stratified (resample within each task) because tasks
differ far more than runs of the same task do: a CMAPSS run costs several times a
toy fix, and a plain bootstrap would mostly measure how many CMAPSS runs landed in
each draw. Fixed random seed, so the same results always print the same interval.
Cost is skipped when any run has no price, rather than averaging a partial sum.

**Baselines keep tokens and wall time** (`cli_eval._write_baseline`). Otherwise a
`compare` against a baseline JSON would read their output tokens as 0.

**`miniagent tool-usage`** (`cli_eval.py`, `report.tool_usage`). Counts calls,
failed calls and argument size per tool from an eval's transcripts. It's the
"why" behind the numbers: if arm A uses fewer tokens, this shows whether that's
smaller edits; if it takes more steps, whether that's failed edits. Free: it only
reads files.

## Why write the plan first

Deciding the hypotheses, the metrics and the decision rule before seeing results is
what makes this an experiment rather than a story told after the fact. With five
metrics and two arms, *something* will look different by chance; writing down
which comparison is primary (H1, output tokens) and what counts as "clear" (the
interval excludes zero) keeps the write-up honest. Same idea as pre-registration in
science, or fixing the evaluation protocol before training in ML.
