"""Stage 5 commands: run evals, read the results, compare configs, look at traces.

    miniagent eval --tags smoke --repeats 3 --label baseline     # run the benchmark
    miniagent report                                            # latest eval, per task
    miniagent history                                           # every eval, over time
    miniagent compare baseline-id candidate-id                  # did it get better?
    miniagent tool-usage latest                                 # which tools, how often they failed
    miniagent trace runs/evals/<id>/fix-off-by-one-r0.jsonl     # why did this run fail?
    miniagent export-traces runs/evals/<id>/*.jsonl             # send to Phoenix

Only `eval` calls the model. Everything else reads the results store and the
transcripts, and is free. See docs/stage-5-evals-walkthrough.md.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from miniagent.harness.report import Comparison, Summary, compare, summarize
from miniagent.harness.runner import EvalConfig, estimate_cost, run_eval
from miniagent.harness.store import RunRow, Store
from miniagent.harness.tasks import RUNS_DIR, TASKS_DIR, Task, load_task, load_tasks

console = Console()

DEFAULT_DB = RUNS_DIR / "results.db"
_DB = typer.Option(DEFAULT_DB, help="The results store (SQLite).")
_SAVE_BASELINE = typer.Option(
    None, help="Also write the runs to this JSON file, for `compare` and CI."
)


def _select_tasks(task_ids: list[str] | None, tags: str | None) -> list[Task]:
    if task_ids:
        missing = [t for t in task_ids if not (TASKS_DIR / t / "task.yaml").exists()]
        if missing:
            raise typer.BadParameter(f"unknown tasks: {missing}")
        tasks = [load_task(TASKS_DIR / t) for t in task_ids]
    else:
        tasks = load_tasks()
    if tags:
        wanted = {t.strip() for t in tags.split(",") if t.strip()}
        tasks = [t for t in tasks if wanted & set(t.tags)]
    if not tasks:
        raise typer.BadParameter("no tasks selected")
    return tasks


def _money(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _rate(passes: int, n: int) -> str:
    return f"{passes}/{n} ({passes / n:.0%})" if n else "-"


def register(app: typer.Typer) -> None:
    # Imported here: cli.py imports this module at its end, after these exist.
    from miniagent.cli import (
        _CLEAR_AT,
        _COMPACT_AT,
        _COUNT_TOKENS,
        _EFFORT,
        _MODEL,
        _NOTES,
        _PERMISSIONS,
        _SANDBOX,
        _SERVER_CLEAR_AT,
        _TOOLS,
        _check_sandbox,
        _config,
        _context,
    )

    @app.command("eval")
    def eval_cmd(
        task_ids: Annotated[
            list[str] | None, typer.Argument(help="Tasks to run. Default: all (or --tags).")
        ] = None,
        tags: str = typer.Option(None, help="Only tasks with any of these tags, e.g. 'smoke'."),
        repeats: int = typer.Option(3, help="Runs per task. Agents vary; 3 shows a rate."),
        parallel: int = typer.Option(2, help="Runs at the same time (one container each)."),
        label: str = typer.Option(None, help="Your name for this config, e.g. 'notes-on'."),
        model: str = _MODEL,
        effort: str = _EFFORT,
        tools: str = _TOOLS,
        sandbox: str = _SANDBOX,
        clear_at: int = _CLEAR_AT,
        server_clear_at: int = _SERVER_CLEAR_AT,
        compact_at: int = _COMPACT_AT,
        notes: bool = _NOTES,
        count_tokens: str = _COUNT_TOKENS,
        max_cost: float = typer.Option(None, help="Stop any single run at this many USD."),
        max_total_cost: float = typer.Option(
            1.0, help="Start no new run once the eval has cost this many USD. 0 = no cap."
        ),
        permissions: Path = _PERMISSIONS,
        dry_run: bool = typer.Option(
            False,
            help="Free: a scripted fake model instead of Claude. Checks the plumbing "
            "(sandbox, grading, store, traces); every task should FAIL.",
        ),
        otel: bool = typer.Option(False, help="Send each run's trace to an OTLP endpoint."),
        otel_endpoint: str = typer.Option(
            "http://localhost:6006/v1/traces", envvar="MINIAGENT_OTEL_ENDPOINT"
        ),
        save_baseline: Path = _SAVE_BASELINE,
        db: Path = _DB,
    ) -> None:
        """Run tasks N times each, grade every run, and store the results."""
        tasks = _select_tasks(task_ids, tags)
        _check_sandbox(sandbox)
        context = _context(clear_at, server_clear_at, compact_at, notes, count_tokens)
        if dry_run:
            from miniagent.agent.fake import dry_run_client

            model = model or "dry-run"
            client_factory = dry_run_client
            label = label or "dry-run"
        else:
            _config(model, effort, tools)  # validates model, credentials and tool names
            client_factory = None
        cfg = EvalConfig(
            label=label or "default",
            model=model,
            effort=effort,
            tools=[t.strip() for t in tools.split(",") if t.strip()] if tools else None,
            context=context,
            max_cost_per_run=max_cost,
            sandbox=sandbox,
            permissions=permissions,
        )
        store = Store(db)
        estimate = None if dry_run else estimate_cost(store, tasks, cfg.model, repeats)
        cap = max_total_cost or None
        console.print(
            f"[bold]eval[/bold] {len(tasks)} tasks x {repeats} runs = {len(tasks) * repeats} "
            f"runs, {parallel} at a time, model {cfg.model}, label '{cfg.label}'"
        )
        console.print(
            f"expected cost: {_money(estimate) if estimate is not None else 'unknown (no history)'}"
            f"   cap: {_money(cap) if cap else 'none'}"
        )
        if sandbox == "docker":
            from miniagent.sandbox import ensure_image

            ensure_image(log=console.print)  # once, before parallel runs race to build it

        provider = None
        if otel:
            from miniagent.observability.traces import otlp_provider

            provider = otlp_provider(otel_endpoint)
            console.print(f"traces -> {otel_endpoint}")

        def done(row: RunRow, n: int, total: int) -> None:
            verdict = "[green]PASS[/green]" if row.passed else f"[red]FAIL[/red] {row.failure}"
            console.print(
                f"[{n}/{total}] {row.task_id} r{row.repeat}: {verdict}  steps {row.steps}  "
                f"{_money(row.cost_usd)}  {row.wall_time_s:.0f}s"
            )
            if row.failure == "crash":
                console.print(f"  [red]{row.summary}[/red]")
            if provider and row.transcript and Path(row.transcript).exists():
                from miniagent.observability.traces import export_transcript, load_transcript

                export_transcript(load_transcript(Path(row.transcript)), provider)

        try:
            outcome = run_eval(
                tasks,
                cfg,
                store,
                repeats=repeats,
                parallel=parallel,
                max_total_cost=cap,
                dry_run=dry_run,
                client_factory=client_factory,
                on_run_done=done,
            )
        finally:
            if provider:
                provider.shutdown()  # flushes the batch of spans still queued
        if outcome.stopped_by:
            console.print(
                f"[yellow]stopped early ({outcome.stopped_by}): "
                f"{outcome.skipped} runs not started[/yellow]"
            )
        _print_summary(summarize(outcome.runs))
        console.print(f"eval id: {outcome.eval.id}   results: {db}")
        if save_baseline:
            _write_baseline(save_baseline, outcome.eval.model_dump(), outcome.runs)
            console.print(f"baseline written: {save_baseline}")

    @app.command("report")
    def report_cmd(
        eval_ref: Annotated[str, typer.Argument(help="Eval id or prefix; or 'latest'.")] = "latest",
        failures: bool = typer.Option(False, help="List every failed run and its transcript."),
        db: Path = _DB,
    ) -> None:
        """Per-task results of one eval. Free."""
        store = Store(db)
        ev = _get_eval(store, eval_ref)
        runs = store.runs(ev.id)
        dirty = " (uncommitted changes)" if ev.git_dirty else ""
        console.print(
            f"[bold]{ev.id}[/bold]  commit {ev.git_commit}{dirty}  model {ev.model}  "
            f"config {ev.config_hash}{'  DRY RUN' if ev.dry_run else ''}"
        )
        _print_summary(summarize(runs))
        if failures:
            for r in runs:
                if not r.passed:
                    console.print(
                        f"[red]{r.failure:11}[/red] {r.task_id} r{r.repeat}: "
                        f"{r.summary.splitlines()[0][:100] if r.summary else ''}\n"
                        f"            miniagent trace {r.transcript}"
                    )

    @app.command("history")
    def history_cmd(
        limit: int = typer.Option(20, help="How many evals, newest first."),
        all_: bool = typer.Option(False, "--all", help="Include dry runs."),
        db: Path = _DB,
    ) -> None:
        """Every eval over time: pass rate, cost, commit and config. Free."""
        store = Store(db)
        table = Table("eval", "commit", "model", "config", "runs", "pass rate", "95% CI",
                      "pass^k", "cost", "cost/pass")  # fmt: skip
        for ev in reversed(store.evals(include_dry_runs=all_, limit=limit)):
            s = summarize(store.runs(ev.id))
            lo, hi = s.interval
            table.add_row(
                ev.id,
                ev.git_commit + ("*" if ev.git_dirty else ""),
                ev.model,
                ev.config_hash,
                str(s.runs),
                f"{s.pass_rate:.0%}",
                f"{lo:.0%}-{hi:.0%}",
                f"{s.pass_all_k:.0%}",
                _money(s.total_cost if s.priced else None),
                _money(s.cost_per_pass),
            )
        console.print(table)
        console.print("[dim]* = agent code had uncommitted changes[/dim]")

    @app.command("compare")
    def compare_cmd(
        base: Annotated[
            str, typer.Argument(help="Eval id/prefix, 'latest', 'previous', or a baseline .json.")
        ],  # noqa: E501
        candidate: Annotated[str, typer.Argument(help="Same forms as BASE.")] = "latest",
        tolerance: float = typer.Option(
            0.2, help="How far the pass rate may fall before it counts as a regression."
        ),
        fail_on_regression: bool = typer.Option(
            False, help="Exit 1 on a regression (the CI gate uses this)."
        ),
        db: Path = _DB,
    ) -> None:
        """Compare two evals task by task. Free."""
        store = Store(db)
        cmp = compare(_load_side(store, base), _load_side(store, candidate), tolerance)
        _print_comparison(cmp, base, candidate)
        if fail_on_regression and cmp.regressed:
            raise typer.Exit(1)

    @app.command("tool-usage")
    def tool_usage_cmd(
        eval_ref: Annotated[str, typer.Argument(help="Eval id or prefix; or 'latest'.")] = "latest",
        db: Path = _DB,
    ) -> None:
        """Which tools an eval's runs called, how often they failed, and how much the
        model wrote into their arguments. Reads the transcripts. Free."""
        from miniagent.harness.report import tool_usage
        from miniagent.observability.traces import load_transcript

        store = Store(db)
        ev = _get_eval(store, eval_ref)
        paths = [Path(r.transcript) for r in store.runs(ev.id) if r.transcript]
        found = [p for p in paths if p.exists()]
        table = Table("tool", "calls", "per run", "errors", "error rate", "mean arg chars")
        for u in tool_usage([load_transcript(p) for p in found]):
            table.add_row(
                u.name,
                str(u.calls),
                f"{u.calls / len(found):.1f}",
                str(u.errors),
                f"{u.error_rate:.0%}",
                f"{u.mean_input_chars:.0f}",
            )
        console.print(f"[bold]{ev.id}[/bold]  {len(found)} transcripts")
        console.print(table)
        if len(found) < len(paths):
            console.print(f"[yellow]{len(paths) - len(found)} transcripts missing[/yellow]")

    @app.command("trace")
    def trace_cmd(
        transcript: Annotated[Path, typer.Argument(help="A run transcript (.jsonl).")],
    ) -> None:
        """Print a run as a timeline: each model call and tool call, with time and
        tokens. The quickest way to see why a run failed. Free."""
        from miniagent.observability.traces import load_transcript, timeline

        for line in timeline(load_transcript(transcript)):
            console.print(line, markup=False, highlight=False)

    @app.command("export-traces")
    def export_traces_cmd(
        transcripts: Annotated[list[Path], typer.Argument(help="Run transcripts (.jsonl).")],
        endpoint: str = typer.Option(
            "http://localhost:6006/v1/traces",
            envvar="MINIAGENT_OTEL_ENDPOINT",
            help="OTLP/HTTP traces endpoint. Default: a local Phoenix.",
        ),  # fmt: skip
        project: str = typer.Option("miniagent", help="Phoenix project name."),
    ) -> None:
        """Send past runs to an OpenTelemetry backend as traces (one per run). Free:
        it reads transcripts; nothing runs. Re-exporting a run makes a second trace."""
        from miniagent.observability.traces import (
            export_transcript,
            load_transcript,
            otlp_provider,
        )

        provider = otlp_provider(endpoint, project)
        spans = 0
        for path in transcripts:
            spans += export_transcript(load_transcript(path), provider)
        provider.shutdown()
        console.print(f"sent {len(transcripts)} traces ({spans} spans) to {endpoint}")


def _get_eval(store: Store, ref: str):
    try:
        return store.get_eval(ref)
    except KeyError as exc:
        raise typer.BadParameter(str(exc.args[0])) from exc


def _load_side(store: Store, ref: str) -> list[RunRow]:
    if ref.endswith(".json"):
        data = json.loads(Path(ref).read_text())
        return [RunRow.model_validate(r) for r in data["runs"]]
    return store.runs(_get_eval(store, ref).id)


def _write_baseline(path: Path, ev: dict, runs: list[RunRow]) -> None:
    keep = ("id", "created_at", "label", "git_commit", "config_hash", "model", "repeats")
    data = {
        **{k: ev[k] for k in keep},
        # Only what compare needs: no transcripts paths or summaries in the repo.
        "runs": [
            r.model_dump(
                include={
                    "task_id",
                    "repeat",
                    "passed",
                    "failure",
                    "steps",
                    "cost_usd",
                    "output_tokens",  # for compare's per-run efficiency table
                    "wall_time_s",
                }
            )
            for r in sorted(runs, key=lambda r: (r.task_id, r.repeat))
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _print_summary(s: Summary) -> None:
    table = Table("task", "passed", "failures", "steps", "cost", "time", "metrics")
    for t in s.tasks:
        fails = ", ".join(f"{k} {v}" for k, v in sorted(t.failures.items()))
        metrics = "  ".join(f"{k}={v:.2f}" for k, v in t.metrics.items())
        color = "green" if t.passes == t.n else "red" if t.passes == 0 else "yellow"
        table.add_row(
            t.task_id,
            f"[{color}]{_rate(t.passes, t.n)}[/{color}]",
            fails,
            f"{t.mean_steps:.1f}",
            _money(t.mean_cost),
            f"{t.mean_wall_s:.0f}s",
            metrics,
        )
    console.print(table)
    lo, hi = s.interval
    console.print(
        f"pass rate {_rate(s.passes, s.runs)}  95% CI {lo:.0%}-{hi:.0%}   "
        f"pass@k {s.pass_at_k:.0%}  pass^k {s.pass_all_k:.0%}   "
        f"cost {_money(s.total_cost if s.priced else None)}  "
        f"per pass {_money(s.cost_per_pass)}"
    )
    if s.failures:
        console.print("failures: " + ", ".join(f"{k} {v}" for k, v in s.failures.most_common()))


def _print_comparison(cmp: Comparison, base: str, cand: str) -> None:
    table = Table("task", f"base ({base})", f"candidate ({cand})", "change")
    for t in cmp.tasks:
        d = t.delta
        color = "green" if d > 0 else "red" if d < 0 else "dim"
        table.add_row(
            t.task_id,
            _rate(t.base.passes, t.base.n),
            _rate(t.cand.passes, t.cand.n),
            f"[{color}]{d:+.0%}[/{color}]",
        )
    console.print(table)
    b, c = cmp.base, cmp.cand
    console.print(
        f"pass rate {b.pass_rate:.0%} -> {c.pass_rate:.0%} ({cmp.delta:+.0%})   "
        f"cost/pass {_money(b.cost_per_pass)} -> {_money(c.cost_per_pass)}"
    )
    _print_efficiency(cmp)
    if cmp.broken:
        console.print(f"[red]never passes now:[/red] {', '.join(cmp.broken)}")
    if cmp.fixed:
        console.print(f"[green]passes now:[/green] {', '.join(cmp.fixed)}")
    for side, ids in (("base", cmp.only_in_base), ("candidate", cmp.only_in_cand)):
        if ids:
            console.print(f"[dim]only in {side}, not compared: {', '.join(ids)}[/dim]")
    if cmp.overlap:
        console.print(
            "[dim]the 95% intervals overlap: this difference may be noise; "
            "more repeats would tell[/dim]"
        )
    if cmp.regressed:
        console.print(f"[red]REGRESSION: pass rate fell more than {cmp.tolerance:.0%}[/red]")
    else:
        console.print(f"[green]no regression[/green] (tolerance {cmp.tolerance:.0%})")


def _print_efficiency(cmp: Comparison) -> None:
    """Per-run means and the 95% bootstrap interval of each change. A row is marked
    when its interval excludes zero; the rest may be noise."""
    if not cmp.efficiency:
        return
    table = Table("per run (mean)", "base", "candidate", "change", "95% CI of change", "")
    for m in cmp.efficiency:
        fmt = "{:.4f}" if m.name.startswith("cost") else "{:.1f}"
        lo, hi = m.interval
        table.add_row(
            m.name,
            fmt.format(m.base_mean),
            fmt.format(m.cand_mean),
            f"{m.relative:+.0%}" if m.relative is not None else fmt.format(m.delta),
            f"{fmt.format(lo)} to {fmt.format(hi)}",
            "[bold]clear[/bold]" if m.clear else "[dim]may be noise[/dim]",
        )
    console.print(table)
