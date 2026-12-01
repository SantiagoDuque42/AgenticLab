"""Turn run rows into the numbers you compare: pass rates, cost, failure types.

The numbers, and why each one:

- pass rate: passed runs / all runs. The headline.
- 95% interval (Wilson): how much of that rate could be luck. With 15 runs, a 60%
  pass rate is really "somewhere between about 36% and 80%". Two configs whose
  intervals overlap a lot have not been shown to differ; run more repeats first.
- pass@k: share of tasks solved in at least one of their k runs ("can it do it").
- pass^k: share of tasks solved in all k runs ("can you rely on it"). An agent you
  leave unattended needs pass^k, and it drops fast as k grows when tasks are flaky.
- cost per pass: total cost / passed runs. A cheap model that passes half as often
  can still cost more per solved task.
- failures by type: tests_red, step_limit, timeout... A change that turns
  step_limit into tests_red is progress you'd miss in the pass rate alone.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from miniagent.harness.store import RunRow


def wilson_interval(passes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a pass rate. Better than "rate +/- 2 standard
    errors" for small n and rates near 0 or 1, where that one leaves [0, 1]."""
    if n == 0:
        return (0.0, 0.0)
    p = passes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass
class TaskStats:
    task_id: str
    n: int
    passes: int
    mean_cost: float | None
    mean_steps: float
    mean_wall_s: float
    failures: Counter[str]
    metrics: dict[str, float]  # mean of each metric over runs that reported it

    @property
    def pass_rate(self) -> float:
        return self.passes / self.n if self.n else 0.0


@dataclass
class Summary:
    tasks: list[TaskStats]
    runs: int
    passes: int
    total_cost: float
    priced: bool  # False if some run's model has no price, so total_cost is partial
    failures: Counter[str] = field(default_factory=Counter)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.runs if self.runs else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.passes, self.runs)

    @property
    def pass_at_k(self) -> float:
        return sum(t.passes > 0 for t in self.tasks) / len(self.tasks) if self.tasks else 0.0

    @property
    def pass_all_k(self) -> float:
        return sum(t.passes == t.n for t in self.tasks) / len(self.tasks) if self.tasks else 0.0

    @property
    def cost_per_pass(self) -> float | None:
        return self.total_cost / self.passes if self.passes and self.priced else None

    @property
    def mean_cost(self) -> float | None:
        return self.total_cost / self.runs if self.runs and self.priced else None


def summarize(runs: list[RunRow]) -> Summary:
    by_task: dict[str, list[RunRow]] = defaultdict(list)
    for r in runs:
        by_task[r.task_id].append(r)
    tasks = []
    for task_id in sorted(by_task):
        rows = by_task[task_id]
        metric_values: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            for name, value in r.metrics.items():
                metric_values[name].append(value)
        costs = [r.cost_usd for r in rows if r.cost_usd is not None]
        tasks.append(
            TaskStats(
                task_id=task_id,
                n=len(rows),
                passes=sum(r.passed for r in rows),
                mean_cost=_mean(costs) if len(costs) == len(rows) else None,
                mean_steps=_mean([r.steps for r in rows]) or 0.0,
                mean_wall_s=_mean([r.wall_time_s for r in rows]) or 0.0,
                failures=Counter(r.failure for r in rows if not r.passed),
                metrics={k: sum(v) / len(v) for k, v in metric_values.items()},
            )
        )
    return Summary(
        tasks=tasks,
        runs=len(runs),
        passes=sum(r.passed for r in runs),
        total_cost=sum(r.cost_usd or 0.0 for r in runs),
        priced=all(r.cost_usd is not None for r in runs),
        failures=Counter(r.failure for r in runs if not r.passed),
    )


@dataclass
class TaskDelta:
    task_id: str
    base: TaskStats
    cand: TaskStats

    @property
    def delta(self) -> float:
        return self.cand.pass_rate - self.base.pass_rate


@dataclass
class Comparison:
    base: Summary
    cand: Summary
    tasks: list[TaskDelta]
    only_in_base: list[str]
    only_in_cand: list[str]
    tolerance: float

    @property
    def delta(self) -> float:
        return self.cand.pass_rate - self.base.pass_rate

    @property
    def regressed(self) -> bool:
        """The CI gate's rule: the candidate's pass rate fell by more than
        `tolerance`. A tolerance is needed because the agent isn't deterministic: with
        5 tasks run once each, one unlucky run moves the rate by 0.2, so a zero
        tolerance fails PRs that changed nothing."""
        return self.delta < -self.tolerance - 1e-9

    @property
    def broken(self) -> list[str]:
        """Tasks that passed at least once before and never now."""
        return [t.task_id for t in self.tasks if t.base.passes > 0 and t.cand.passes == 0]

    @property
    def fixed(self) -> list[str]:
        return [t.task_id for t in self.tasks if t.base.passes == 0 and t.cand.passes > 0]

    @property
    def overlap(self) -> bool:
        """Do the two 95% intervals overlap? If so, the difference may be noise."""
        (b_lo, b_hi), (c_lo, c_hi) = self.base.interval, self.cand.interval
        return b_lo <= c_hi and c_lo <= b_hi


def compare(base: list[RunRow], cand: list[RunRow], tolerance: float = 0.2) -> Comparison:
    """Compare two sets of runs on the tasks they have in common. Tasks only one side
    ran are listed but left out of both pass rates, so adding a task to the suite
    doesn't look like a regression."""
    base_ids = {r.task_id for r in base}
    cand_ids = {r.task_id for r in cand}
    common = base_ids & cand_ids
    b = summarize([r for r in base if r.task_id in common])
    c = summarize([r for r in cand if r.task_id in common])
    cand_by_id = {t.task_id: t for t in c.tasks}
    return Comparison(
        base=b,
        cand=c,
        tasks=[TaskDelta(t.task_id, t, cand_by_id[t.task_id]) for t in b.tasks],
        only_in_base=sorted(base_ids - common),
        only_in_cand=sorted(cand_ids - common),
        tolerance=tolerance,
    )
