"""Traces from transcripts: every run's JSONL transcript, as OpenTelemetry spans.

The design choice: the agent loop does no tracing. It writes its transcript, as it
always has (now with timings), and this module turns a finished transcript into a
trace and sends it to any OpenTelemetry backend: Arize Phoenix (see
docker/observability/compose.yaml), Langfuse, Jaeger, Honeycomb...

Why not call the OpenTelemetry API inside the loop, the usual way?
- one record, many views: the transcript stays the single source of truth. A trace,
  the terminal timeline (`miniagent trace`) and the results table are all views of it;
- the backend can be down, slow or not installed, and runs don't notice;
- old runs can be exported again later, e.g. to a new backend;
- the loop stays free of observability code, which is what the plan asked for.
The cost: traces appear when a run ends, not live. For runs of a few minutes that's
fine; a long-lived service would want live spans.

The trace of one run:

    invoke_agent <task>               AGENT   whole run; outcome, cost, eval id
      step 1                          CHAIN
        chat <model>                  LLM     tokens, cache, stop reason, reply
        execute_tool read_file        TOOL    input, output, error status
      step 2 ...
      context compact                 CHAIN   when the history was summarized

Attributes use two vocabularies at once: the OpenTelemetry GenAI semantic
conventions (`gen_ai.*`, the vendor-neutral standard) and OpenInference
(`openinference.span.kind`, `llm.*`, `input.value`...), which is what Phoenix reads
to draw LLM and tool spans with their token counts. Both are just attributes, so one
span can carry both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode

SERVICE_NAME = "miniagent"
DEFAULT_ENDPOINT = "http://localhost:6006/v1/traces"  # Phoenix's OTLP/HTTP endpoint
MAX_ATTR_CHARS = 4000  # big tool outputs are cut; the transcript keeps them whole


def load_transcript(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------- timings ----


@dataclass
class StepTiming:
    record: dict[str, Any]
    start: float  # Unix seconds
    model_end: float
    tool_spans: list[tuple[float, float]]  # (start, end) per tool result
    end: float


def _timings(records: list[dict[str, Any]]) -> tuple[float, float, list[StepTiming]]:
    """Wall-clock times for the run and each step.

    Transcripts written since Stage 5 carry `started_at`, `model_s` and
    `tool_durations_s`. Older ones have no times at all; for those the run's
    wall_time_s is spread evenly over the steps, so they can still be exported,
    with honest structure and approximate timing (marked on the root span)."""
    steps = [r for r in records if r.get("event") == "step"]
    end_rec = next((r for r in records if r.get("event") == "end"), {})
    start_rec = next((r for r in records if r.get("event") == "start"), {})
    wall = float(end_rec.get("result", {}).get("wall_time_s") or len(steps) or 1)

    run_start = start_rec.get("ts") or (steps[0].get("started_at") if steps else None)
    if run_start is None:
        run_start = 0.0  # no clock at all: a synthetic timeline from 0
    run_end = end_rec.get("ts") or run_start + wall

    out = []
    per_step = wall / max(1, len(steps))
    for i, rec in enumerate(steps):
        n_tools = len(rec.get("tool_results", []))
        if "started_at" in rec:
            start = rec["started_at"]
            model_end = start + rec.get("model_s", 0.0)
            durations = rec.get("tool_durations_s") or [0.0] * n_tools
        else:
            start = run_start + i * per_step
            model_end = start + per_step / 2
            durations = [per_step / 2 / max(1, n_tools)] * n_tools
        spans, t = [], model_end
        for d in durations:
            spans.append((t, t + d))
            t += d
        out.append(StepTiming(rec, start, model_end, spans, t))
    return run_start, max(run_end, out[-1].end if out else run_start), out


# --------------------------------------------------------------- timeline ----


def timeline(records: list[dict[str, Any]]) -> list[str]:
    """A plain-text story of a run, for reading why it failed: one line per model
    call and per tool call, with time, tokens and the first line of each result."""
    run_start, _, steps = _timings(records)
    lines = []
    start = next((r for r in records if r.get("event") == "start"), None)
    if start:
        cfg = start.get("config", {})
        lines.append(f"task {start.get('task_id')}  model {cfg.get('model')}")
    by_step: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        if r.get("event") in ("context", "permission"):
            by_step.setdefault(r.get("step", 0), []).append(r)
    for st in steps:
        rec = st.record
        usage = rec.get("usage", {})
        size = rec.get("context_actual") or usage.get("input_tokens", 0)
        at = max(0.0, st.start - run_start)
        lines.append(
            f"[{at:7.1f}s] step {rec['step']}  model {st.model_end - st.start:.1f}s"
            f"  context {size:,}  out {usage.get('output_tokens', 0)}  -> {rec.get('stop_reason')}"
        )
        for ev in by_step.get(rec["step"], []):
            if ev["event"] == "context":
                lines.append(
                    f"           context {ev.get('kind')}: "
                    f"{ev.get('tokens_before', 0):,} -> {ev.get('tokens_after', 0):,} tokens"
                )
            else:
                lines.append(f"           permission {ev['decision']}: {ev['tool']}")
        for block in rec.get("content", []):
            if block.get("type") == "text" and block.get("text", "").strip():
                lines.append(f"           says: {_first_line(block['text'], 100)}")
        uses = [b for b in rec.get("content", []) if b.get("type") == "tool_use"]
        for use, result, (t0, t1) in zip(
            uses, rec.get("tool_results", []), st.tool_spans, strict=False
        ):
            mark = "ERR" if result.get("is_error") else "ok "
            lines.append(
                f"           {mark} {use['name']}({_short(use.get('input', {}))}) {t1 - t0:.1f}s"
                f"  -> {_first_line(result.get('content', ''), 80)}"
            )
    end = next((r for r in records if r.get("event") == "end"), None)
    if end:
        res = end["result"]
        cost = res.get("cost_usd")
        lines.append(
            f"end: {res.get('stop_reason')}  steps {res.get('steps')}  "
            f"cost {'n/a' if cost is None else f'${cost:.4f}'}  wall {res.get('wall_time_s')}s"
        )
    grade = next((r for r in records if r.get("event") == "grade"), None)
    if grade:
        verdict = "PASS" if grade["passed"] else f"FAIL ({grade['failure']})"
        metrics = "  ".join(f"{k}={v:.3f}" for k, v in grade.get("metrics", {}).items())
        lines.append(f"grade: {verdict}  {metrics}".rstrip())
    return lines


def _first_line(text: str, width: int) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line if len(line) <= width else line[: width - 3] + "..."


def _short(tool_input: dict[str, Any]) -> str:
    if "command" in tool_input:
        return repr(_first_line(str(tool_input["command"]), 60))
    parts = [f"{k}={_first_line(str(v), 40)!r}" for k, v in tool_input.items() if v is not None]
    return ", ".join(parts)[:100]


# ----------------------------------------------------------------- export ----


def make_provider(exporter: SpanExporter, project: str = SERVICE_NAME) -> TracerProvider:
    """A provider of our own, not the global one: exporting is a batch job, and a
    private provider can't clash with anything else in the process."""
    resource = Resource.create(
        {
            "service.name": SERVICE_NAME,
            # Phoenix groups traces into projects by this attribute.
            "openinference.project.name": project,
        }
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider


def otlp_provider(endpoint: str = DEFAULT_ENDPOINT, project: str = SERVICE_NAME):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return make_provider(OTLPSpanExporter(endpoint=endpoint), project)


def _ns(seconds: float) -> int:
    return int(seconds * 1_000_000_000)


def _clip(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= MAX_ATTR_CHARS else text[:MAX_ATTR_CHARS] + "...[cut]"


def export_transcript(records: list[dict[str, Any]], provider: TracerProvider) -> int:
    """Emit one trace for one run. Returns the number of spans made."""
    tracer = provider.get_tracer("miniagent.observability")
    start_rec = next((r for r in records if r.get("event") == "start"), {})
    end_res = next((r for r in records if r.get("event") == "end"), {}).get("result", {})
    grade = next((r for r in records if r.get("event") == "grade"), None)
    model = start_rec.get("config", {}).get("model", "unknown")
    task_id = start_rec.get("task_id", "unknown")
    run_start, run_end, steps = _timings(records)

    root_attrs: dict[str, Any] = {
        "openinference.span.kind": "AGENT",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "miniagent",
        "gen_ai.request.model": model,
        "miniagent.task_id": task_id,
        "miniagent.stop_reason": str(end_res.get("stop_reason", "")),
        "miniagent.steps": int(end_res.get("steps", 0)),
        "miniagent.timing": "recorded" if steps and "started_at" in steps[0].record else "approx",
        "input.value": _clip(start_rec.get("prompt", "")),
        "output.value": _clip(end_res.get("summary", "")),
        "llm.token_count.prompt": int(
            end_res.get("input_tokens", 0)
            + end_res.get("cache_read_tokens", 0)
            + end_res.get("cache_write_tokens", 0)
        ),
        "llm.token_count.completion": int(end_res.get("output_tokens", 0)),
    }
    if end_res.get("cost_usd") is not None:
        root_attrs["miniagent.cost_usd"] = float(end_res["cost_usd"])
    if grade:
        root_attrs.update(
            {
                "miniagent.passed": bool(grade["passed"]),
                "miniagent.failure": grade["failure"],
                "miniagent.eval_id": grade.get("eval_id", ""),
                "miniagent.label": grade.get("label", ""),
                "miniagent.repeat": int(grade.get("repeat", 0)),
            }
        )
        for name, value in grade.get("metrics", {}).items():
            root_attrs[f"miniagent.metric.{name}"] = float(value)

    count = 0
    root = tracer.start_span(f"invoke_agent {task_id}", start_time=_ns(run_start))
    root.set_attributes(root_attrs)
    root_ctx = trace.set_span_in_context(root)
    failed = (grade and not grade["passed"]) or end_res.get("stop_reason") == "error"
    root.set_status(Status(StatusCode.ERROR if failed else StatusCode.OK))

    side_events = [r for r in records if r.get("event") in ("context", "permission")]
    for st in steps:
        rec = st.record
        step_span = tracer.start_span(
            f"step {rec['step']}", context=root_ctx, start_time=_ns(st.start)
        )
        step_span.set_attribute("openinference.span.kind", "CHAIN")
        step_ctx = trace.set_span_in_context(step_span)
        count += 1 + _chat_span(tracer, step_ctx, rec, model, st)
        count += _tool_spans(tracer, step_ctx, rec, st)
        for ev in side_events:
            if ev.get("step") == rec["step"] and ev["event"] == "permission":
                step_span.add_event(
                    f"permission.{ev['decision']}",
                    {"tool": ev["tool"], "input": _clip(ev.get("input", {}))},
                )
        step_span.end(end_time=_ns(st.end))

    for ev in side_events:
        if ev["event"] != "context":
            continue
        at = ev.get("ts", run_start)
        span = tracer.start_span(f"context {ev.get('kind')}", context=root_ctx, start_time=_ns(at))
        span.set_attributes(
            {
                "openinference.span.kind": "CHAIN",
                "miniagent.context.tokens_before": int(ev.get("tokens_before", 0)),
                "miniagent.context.tokens_after": int(ev.get("tokens_after", 0)),
            }
        )
        span.end(end_time=_ns(at))
        count += 1

    root.end(end_time=_ns(run_end))
    return count + 1


def _chat_span(tracer, ctx, rec: dict[str, Any], model: str, st: StepTiming) -> int:
    usage = rec.get("usage", {})
    uncached = usage.get("input_tokens", 0)
    cache_read = usage.get("cache_read_input_tokens") or 0
    cache_write = usage.get("cache_creation_input_tokens") or 0
    prompt = uncached + cache_read + cache_write
    out = usage.get("output_tokens", 0)
    texts = [b.get("text", "") for b in rec.get("content", []) if b.get("type") == "text"]
    uses = [
        {"name": b["name"], "input": b.get("input")}
        for b in rec.get("content", [])
        if b.get("type") == "tool_use"
    ]
    span = tracer.start_span(f"chat {model}", context=ctx, start_time=_ns(st.start))
    span.set_attributes(
        {
            "openinference.span.kind": "LLM",
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "anthropic",
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": prompt,
            "gen_ai.usage.output_tokens": out,
            "gen_ai.usage.cache_read.input_tokens": cache_read,
            "gen_ai.usage.cache_creation.input_tokens": cache_write,
            "gen_ai.response.finish_reasons": [str(rec.get("stop_reason"))],
            "llm.model_name": model,
            "llm.provider": "anthropic",
            "llm.token_count.prompt": prompt,
            "llm.token_count.completion": out,
            "llm.token_count.total": prompt + out,
            "llm.token_count.prompt_details.cache_read": cache_read,
            "llm.token_count.prompt_details.cache_write": cache_write,
            "input.value": f"step {rec['step']}: {prompt:,} tokens of context",
            "output.value": _clip("\n".join(texts) or uses),
        }
    )
    span.end(end_time=_ns(st.model_end))
    return 1


def _tool_spans(tracer, ctx, rec: dict[str, Any], st: StepTiming) -> int:
    uses = [b for b in rec.get("content", []) if b.get("type") == "tool_use"]
    count = 0
    for use, result, (t0, t1) in zip(
        uses, rec.get("tool_results", []), st.tool_spans, strict=False
    ):
        span = tracer.start_span(f"execute_tool {use['name']}", context=ctx, start_time=_ns(t0))
        span.set_attributes(
            {
                "openinference.span.kind": "TOOL",
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": use["name"],
                "gen_ai.tool.call.id": use.get("id", ""),
                "tool.name": use["name"],
                "input.value": _clip(use.get("input", {})),
                "output.value": _clip(result.get("content", "")),
            }
        )
        if result.get("is_error"):
            span.set_status(Status(StatusCode.ERROR, _first_line(result.get("content", ""), 200)))
        span.end(end_time=_ns(t1))
        count += 1
    return count
