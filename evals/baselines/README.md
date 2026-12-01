# Baselines

Results the CI smoke gate compares a pull request against. A baseline is a small JSON
file written by `miniagent eval --save-baseline`: which runs passed and why not, per
task, plus the commit and config they came from. No transcripts, no code.

Create or refresh the smoke baseline from `main` (costs about $0.05 to $0.15 on Haiku):

    uv run --env-file .env miniagent eval --tags smoke --repeats 3 \
        --model claude-haiku-5-5 --label smoke-baseline \
        --save-baseline evals/baselines/smoke.json

Commit `smoke.json`. Until it exists, the `run-bench` job runs and reports, but has
nothing to compare against, so it can't fail a PR.

Refresh it when a change is meant to move the numbers (a better prompt, a new task in
the smoke set), in the same PR, so the reviewer sees the new baseline next to the
change that earned it.
