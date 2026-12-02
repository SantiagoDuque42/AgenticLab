"""Stage 5 tests: eval runner, results store, report maths, traces. All free: the
model is a scripted fake and nothing runs in Docker."""

import json
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typer.testing import CliRunner

from miniagent.agent.fake import ScriptedClient, dry_run_client, text, tool_call
from miniagent.agent.types import StopReason
from miniagent.cli import app
from miniagent.harness.report import (
    bootstrap_diff_interval,
    compare,
    summarize,
    tool_usage,
    wilson_interval,
)
from miniagent.harness.runner import EvalConfig, classify, estimate_cost, run_eval, run_one
from miniagent.harness.store import RunRow, Store
from miniagent.harness.tasks import TASKS_DIR, load_task
from miniagent.observability.traces import (
    export_transcript,
    load_transcript,
    make_provider,
    timeline,
)

FIXED_CHUNKS = '''def chunk(items: list, size: int) -> list[list]:
    """Split `items` into consecutive chunks of at most `size` items."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [items[i : i + size] for i in range(0, len(items), size)]
'''

TOY = load_task(TASKS_DIR / "fix-off-by-one")
# Priced model name, so the fake usage turns into a real (tiny) cost.
CFG = EvalConfig(label="test", model="claude-haiku-5-5", sandbox="none")


def fixing_client() -> ScriptedClient:
    return ScriptedClient(
        [
            tool_call("t1", "write_file", {"path": "src/chunks.py", "content": FIXED_CHUNKS}),
            tool_call("t2", "run_tests", {}),
            text("Fixed the range bound."),
        ]
    )


def looping_client() -> ScriptedClient:
    return ScriptedClient([tool_call(f"t{i}", "run_tests", {}) for i in range(50)])


# ------------------------------------------------------------------ runner ----


def test_classify():
    assert classify(StopReason.FINISHED, True) == "passed"
    assert classify(StopReason.STEP_LIMIT, True) == "passed"  # the outcome counts
    assert classify(StopReason.FINISHED, False) == "tests_red"
    assert classify(StopReason.STEP_LIMIT, False) == "step_limit"
    assert classify(StopReason.BUDGET, False) == "budget"


def test_run_one_passes_and_records_the_grade(tmp_path: Path):
    transcript = tmp_path / "r.jsonl"
    row = run_one(TOY, CFG, 0, transcript, eval_id="e1", client_factory=fixing_client)
    assert row.passed and row.failure == "passed"
    assert row.steps == 3 and row.cost_usd and row.cost_usd > 0
    records = load_transcript(transcript)
    assert [r["event"] for r in records][-2:] == ["end", "grade"]
    assert records[-1]["eval_id"] == "e1" and records[-1]["passed"] is True
    # Stage 5 timing fields: every record stamped, steps timed, one duration per tool.
    assert all("ts" in r for r in records)
    step = next(r for r in records if r["event"] == "step")
    assert "started_at" in step and "model_s" in step
    assert len(step["tool_durations_s"]) == len(step["tool_results"])


def test_run_one_never_raises(tmp_path: Path):
    def broken_client():
        raise RuntimeError("boom")

    row = run_one(TOY, CFG, 0, tmp_path / "r.jsonl", client_factory=broken_client)
    assert not row.passed and row.failure == "crash" and "boom" in row.summary


def test_run_eval_repeats_in_parallel_and_stores_rows(tmp_path: Path):
    store = Store(tmp_path / "results.db")
    tasks = [TOY, load_task(TASKS_DIR / "fix-discount-multi-file")]
    done = []
    out = run_eval(
        tasks,
        CFG,
        store,
        repeats=2,
        parallel=3,
        client_factory=fixing_client,  # fixes the toy task; the other one stays broken
        runs_dir=tmp_path,
        on_run_done=lambda row, n, total: done.append((n, total)),
    )
    assert len(out.runs) == 4 and done[-1] == (4, 4)
    rows = store.runs(out.eval.id)
    by_task = {(r.task_id, r.repeat): r for r in rows}
    assert by_task[("fix-off-by-one", 0)].passed and by_task[("fix-off-by-one", 1)].passed
    assert by_task[("fix-discount-multi-file", 0)].failure == "tests_red"
    assert (tmp_path / "evals" / out.eval.id / "fix-off-by-one-r1.jsonl").exists()
    ev = store.get_eval("latest")
    assert ev.id == out.eval.id and ev.finished_at and ev.repeats == 2
    assert ev.task_ids == ["fix-off-by-one", "fix-discount-multi-file"]


def test_cost_cap_stops_new_runs(tmp_path: Path):
    store = Store(tmp_path / "results.db")
    out = run_eval(
        [TOY],
        CFG,
        store,
        repeats=5,
        parallel=1,
        max_total_cost=1e-9,  # the first run already costs more than this
        client_factory=fixing_client,
        runs_dir=tmp_path,
    )
    assert len(out.runs) == 1 and out.skipped == 4 and out.stopped_by == "cost cap"


def test_step_limit_is_a_failure_type(tmp_path: Path):
    store = Store(tmp_path / "results.db")
    out = run_eval([TOY], CFG, store, repeats=1, client_factory=looping_client, runs_dir=tmp_path)
    assert out.runs[0].failure == "step_limit"


def test_dry_run_client_fails_every_task(tmp_path: Path):
    row = run_one(TOY, CFG, 0, tmp_path / "r.jsonl", client_factory=dry_run_client)
    assert row.failure == "tests_red"


def test_config_hash_ignores_label_but_not_behaviour():
    a = EvalConfig(label="a", model="m")
    assert a.config_hash() == EvalConfig(label="b", model="m").config_hash()
    assert a.config_hash() != EvalConfig(label="a", model="m", tools=["bash"]).config_hash()
    assert a.config_hash() != EvalConfig(label="a", model="other").config_hash()


def test_estimate_cost_needs_history_for_every_task(tmp_path: Path):
    store = Store(tmp_path / "results.db")
    assert estimate_cost(store, [TOY], CFG.model, 3) is None
    out = run_eval([TOY], CFG, store, repeats=1, client_factory=fixing_client, runs_dir=tmp_path)
    estimate = estimate_cost(store, [TOY], CFG.model, 3)
    assert estimate == pytest.approx(out.runs[0].cost_usd * 3)


def test_get_eval_by_prefix(tmp_path: Path):
    store = Store(tmp_path / "results.db")
    out = run_eval([TOY], CFG, store, repeats=1, client_factory=fixing_client, runs_dir=tmp_path)
    assert store.get_eval(out.eval.id[:10]).id == out.eval.id
    with pytest.raises(KeyError):
        store.get_eval("nope")


# ------------------------------------------------------------------ report ----


def _rows(task: str, results: str) -> list[RunRow]:
    """'PPF' -> pass, pass, fail."""
    return [
        RunRow(
            task_id=task,
            repeat=i,
            passed=c == "P",
            failure="passed" if c == "P" else "tests_red",
            cost_usd=0.01,
            steps=5,
        )
        for i, c in enumerate(results)
    ]


def test_wilson_interval():
    lo, hi = wilson_interval(9, 15)
    assert 0.35 < lo < 0.37 and 0.80 < hi < 0.82
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(5, 5)[1] == 1.0  # never above 1


def test_summary_pass_at_k_and_pass_all_k():
    s = summarize(_rows("a", "PPP") + _rows("b", "PFF") + _rows("c", "FFF"))
    assert s.pass_rate == pytest.approx(4 / 9)
    assert s.pass_at_k == pytest.approx(2 / 3)  # a and b solved at least once
    assert s.pass_all_k == pytest.approx(1 / 3)  # only a solved every time
    assert s.cost_per_pass == pytest.approx(0.09 / 4)
    assert s.failures["tests_red"] == 5


def test_compare_flags_regression_beyond_tolerance():
    base = _rows("a", "P") + _rows("b", "P") + _rows("c", "P") + _rows("d", "P") + _rows("e", "P")
    one_flake = _rows("a", "F") + _rows("b", "P") + _rows("c", "P") + _rows("d", "P")
    one_flake += _rows("e", "P")
    assert not compare(base, one_flake, tolerance=0.2).regressed  # -20%: within tolerance
    two_down = _rows("a", "F") + _rows("b", "F") + _rows("c", "P") + _rows("d", "P")
    two_down += _rows("e", "P")
    cmp = compare(base, two_down, tolerance=0.2)
    assert cmp.regressed and cmp.broken == ["a", "b"]


def _costly(task: str, costs: list[float], tokens: int = 100) -> list[RunRow]:
    return [
        RunRow(
            task_id=task,
            repeat=i,
            passed=True,
            failure="passed",
            cost_usd=c,
            steps=5,
            output_tokens=tokens,
        )  # fmt: skip
        for i, c in enumerate(costs)
    ]


def test_bootstrap_interval_is_reproducible_and_brackets_the_change():
    base = {"a": [1.0, 1.1, 0.9], "b": [10.0, 11.0, 9.0]}
    cand = {"a": [2.0, 2.1, 1.9], "b": [11.0, 12.0, 10.0]}
    lo, hi = bootstrap_diff_interval(base, cand)
    assert lo > 0 and lo < 1.0 < hi  # true change is +1.0 per run
    assert (lo, hi) == bootstrap_diff_interval(base, cand)  # fixed seed
    # The same numbers on both sides: the interval straddles zero.
    lo, hi = bootstrap_diff_interval(base, base)
    assert lo <= 0 <= hi


def test_compare_reports_per_run_efficiency_when_pass_rates_tie():
    # Both configs pass everything (a ceiling): only cost and tokens can differ.
    base = _costly("a", [0.01, 0.011, 0.009]) + _costly("b", [0.05, 0.055, 0.045])
    cand = _costly("a", [0.02, 0.021, 0.019], 300) + _costly("b", [0.09, 0.1, 0.08], 300)
    cmp = compare(base, cand)
    assert cmp.delta == 0
    by_name = {m.name: m for m in cmp.efficiency}
    assert by_name["cost (USD)"].clear and by_name["cost (USD)"].delta > 0
    assert by_name["output tokens"].delta == pytest.approx(200)
    assert by_name["output tokens"].relative == pytest.approx(2.0)  # +200%, not +20000%
    assert not by_name["steps"].clear  # identical on both sides


def test_efficiency_skips_cost_when_a_run_is_unpriced():
    cand = _costly("a", [0.01, 0.01])
    cand[0].cost_usd = None
    names = [m.name for m in compare(_costly("a", [0.01, 0.01]), cand).efficiency]
    assert "cost (USD)" not in names and "steps" in names


def test_tool_usage_counts_calls_errors_and_argument_size():
    step = {
        "event": "step",
        "content": [
            {"type": "tool_use", "id": "1", "name": "edit_file", "input": {"old_str": "a"}},
            {"type": "tool_use", "id": "2", "name": "edit_file", "input": {"old_str": "b"}},
            {"type": "text", "text": "thinking out loud"},
        ],
        "tool_results": [{"tool_use_id": "2", "is_error": True}, {"tool_use_id": "1"}],
    }
    [edit] = tool_usage([[{"event": "start"}, step], [step]])
    assert (edit.name, edit.calls, edit.errors) == ("edit_file", 4, 2)
    assert edit.error_rate == 0.5 and edit.mean_input_chars == len('{"old_str": "a"}')


def test_compare_ignores_tasks_only_one_side_ran():
    cmp = compare(_rows("a", "P"), _rows("a", "P") + _rows("new", "F"))
    assert not cmp.regressed and cmp.only_in_cand == ["new"]


# ------------------------------------------------------------------ traces ----


def _fixed_run_transcript(tmp_path: Path) -> list[dict]:
    transcript = tmp_path / "r.jsonl"
    run_one(TOY, CFG, 0, transcript, eval_id="e1", client_factory=fixing_client)
    return load_transcript(transcript)


def test_export_builds_one_trace_with_nested_spans(tmp_path: Path):
    exporter = InMemorySpanExporter()
    provider = make_provider(exporter)
    n = export_transcript(_fixed_run_transcript(tmp_path), provider)
    provider.shutdown()
    spans = exporter.get_finished_spans()
    assert len(spans) == n == 1 + 3 * 2 + 2  # root, 3 x (step, chat), 2 tools
    assert len({s.context.trace_id for s in spans}) == 1
    by_name = {s.name: s for s in spans}
    root = by_name["invoke_agent fix-off-by-one"]
    assert root.parent is None
    assert root.attributes["miniagent.passed"] is True
    assert root.attributes["miniagent.eval_id"] == "e1"
    assert root.attributes["openinference.span.kind"] == "AGENT"
    step1 = by_name["step 1"]
    chat = next(
        s for s in spans if s.name.startswith("chat") and s.parent.span_id == step1.context.span_id
    )
    assert chat.name == "chat claude-haiku-5-5"
    assert chat.attributes["gen_ai.usage.input_tokens"] == 160
    assert chat.attributes["llm.token_count.completion"] == 20
    tool = by_name["execute_tool write_file"]
    assert tool.parent.span_id == step1.context.span_id
    assert step1.parent.span_id == root.context.span_id
    assert tool.attributes["tool.name"] == "write_file"
    assert tool.start_time >= chat.end_time  # tools run after the model answered


def test_tool_errors_become_error_spans(tmp_path: Path):
    transcript = tmp_path / "r.jsonl"
    client = ScriptedClient(
        [
            tool_call("t1", "read_file", {"path": "nope.py", "start_line": None, "end_line": None}),
            text("gave up"),
        ]
    )
    run_one(TOY, CFG, 0, transcript, client_factory=lambda: client)
    exporter = InMemorySpanExporter()
    provider = make_provider(exporter)
    export_transcript(load_transcript(transcript), provider)
    provider.shutdown()
    by_name = {s.name: s for s in exporter.get_finished_spans()}
    assert by_name["execute_tool read_file"].status.status_code.name == "ERROR"
    assert by_name["invoke_agent fix-off-by-one"].status.status_code.name == "ERROR"


def test_old_transcripts_without_timings_still_export(tmp_path: Path):
    records = [
        r
        for r in _fixed_run_transcript(tmp_path)
        if r["event"] != "grade"  # pre-Stage 5 runs had no grade record either
    ]
    for r in records:
        for key in ("ts", "started_at", "model_s", "tool_durations_s"):
            r.pop(key, None)
    exporter = InMemorySpanExporter()
    provider = make_provider(exporter)
    export_transcript(records, provider)
    provider.shutdown()
    root = next(s for s in exporter.get_finished_spans() if s.parent is None)
    assert root.attributes["miniagent.timing"] == "approx"


def test_timeline_tells_the_story(tmp_path: Path):
    lines = timeline(_fixed_run_transcript(tmp_path))
    joined = "\n".join(lines)
    assert "write_file(path='src/chunks.py'" in joined
    assert "run_tests()" in joined
    assert lines[-1].startswith("grade: PASS")


# --------------------------------------------------------------------- cli ----


def test_cli_dry_run_eval_report_compare(tmp_path: Path):
    db = str(tmp_path / "results.db")
    baseline = tmp_path / "baseline.json"
    runner = CliRunner(env={"COLUMNS": "200"})
    args = ["eval", "fix-off-by-one", "--dry-run", "--sandbox", "none", "--repeats", "1"]
    res = runner.invoke(app, [*args, "--db", db, "--save-baseline", str(baseline)])
    assert res.exit_code == 0, res.output
    assert "tests_red" in res.output
    data = json.loads(baseline.read_text())
    assert data["runs"][0]["failure"] == "tests_red" and "transcript" not in data["runs"][0]

    assert runner.invoke(app, ["report", "--db", db, "--failures"]).exit_code == 0
    assert "dry-run" in runner.invoke(app, ["history", "--all", "--db", db]).output
    res = runner.invoke(app, ["compare", str(baseline), "latest", "--db", db])
    assert res.exit_code == 0 and "no regression" in res.output
    assert "output tokens" in res.output  # the per-run efficiency table
    res = runner.invoke(app, ["tool-usage", "latest", "--db", db])
    assert res.exit_code == 0 and "list_dir" in res.output, res.output
