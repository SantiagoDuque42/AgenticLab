"""Hidden grading tests for progpy-ema-model: the model must match spec EMA-07
(docs/specs/ema-aileron.md) as reliability engineering's reference implements it."""

import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from progpy import PrognosticsModel

from hidden_tests import reference_ema as ref
from miniagent.harness.metrics import record_metric

REPO = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", category=SyntaxWarning)


def model_class():
    from ema_health.models import AileronEMA

    return AileronEMA


def test_interface():
    cls = model_class()
    assert issubclass(cls, PrognosticsModel)
    assert set(cls.inputs) == {"u", "F"}
    assert set(cls.states) == {"x", "T", "c"}
    assert set(cls.outputs) == {"x", "T"}
    assert set(cls.events) == {"Overheat", "FrictionLimit"}


def test_default_parameters_are_si():
    params = model_class()().parameters
    for name, value in ref.SI.items():
        assert math.isclose(float(params[name]), value, rel_tol=1e-9), (
            f"{name} = {params[name]}, spec says {value} (SI)"
        )


def test_initial_state():
    x0 = model_class()().initialize()
    for name, value in ref.X0.items():
        assert math.isclose(float(x0[name]), value, rel_tol=1e-9, abs_tol=1e-12), name


def test_derivatives_match_reference_everywhere():
    """Random operating points: hot and cold windings, worn screws, both load signs."""
    model = model_class()()
    rng = np.random.default_rng(7)
    for _ in range(200):
        x, T = rng.uniform(-0.05, 0.05), rng.uniform(230.0, 440.0)
        c, u, F = rng.uniform(600.0, 2000.0), rng.uniform(-28.0, 28.0), rng.uniform(-800, 800)
        got = model.dx(model.StateContainer({"x": x, "T": T, "c": c}),
                       model.InputContainer({"u": u, "F": F}))
        want = ref.derivatives(ref.SI, x, T, c, u, F)
        for name, w in zip(("x", "T", "c"), want, strict=True):
            assert math.isclose(float(got[name]), w, rel_tol=1e-7, abs_tol=1e-12), (
                f"d{name}/dt at x={x:.4f} T={T:.1f} c={c:.0f} u={u:.2f} F={F:.0f}: "
                f"{float(got[name])} vs {w}"
            )


def test_outputs():
    model = model_class()()
    z = model.output(model.StateContainer({"x": 0.012, "T": 350.0, "c": 900.0}))
    assert math.isclose(float(z["x"]), 0.012) and math.isclose(float(z["T"]), 350.0)


@pytest.mark.parametrize(
    "T, c",
    [(288.15, 800.0), (358.15, 1200.0), (428.15, 1600.0), (500.0, 2000.0), (250.0, 700.0)],
)
def test_event_states_and_thresholds(T, c):
    model = model_class()()
    x = model.StateContainer({"x": 0.0, "T": T, "c": c})
    got = model.event_state(x)
    for name, want in ref.event_states(ref.SI, T, c).items():
        assert math.isclose(float(got[name]), want, abs_tol=1e-9), (name, T, c)
    met = model.threshold_met(x)
    assert bool(met["Overheat"]) == (T >= ref.SI["T_max"])
    assert bool(met["FrictionLimit"]) == (c >= ref.SI["c_max"])


def test_trajectory_under_arbitrary_inputs():
    """60 s of a two-tone command with a gusty load, at the validated dt."""

    def load_ref(t):
        u = 15 * math.sin(2 * math.pi * 0.7 * t) + 6 * math.sin(2 * math.pi * 2.3 * t)
        return u, 200 * math.sin(2 * math.pi * 0.3 * t) - 80

    model = model_class()()
    sim = model.simulate_to(
        60.0,
        lambda t, x=None: model.InputContainer(dict(zip(("u", "F"), load_ref(t), strict=True))),
        dt=0.01,
        save_freq=60.0,
    )
    _, want, _ = ref.simulate(ref.SI, load_ref, 0.01, t_end=60.0)
    got = sim.states[-1]
    for name, w in zip(("x", "T", "c"), want, strict=True):
        assert math.isclose(float(got[name]), w, rel_tol=1e-6, abs_tol=1e-9), (name, got, want)


def test_registry_entry():
    from ema_health.registry import get

    entry = get("ema")
    assert entry.model is model_class()
    assert entry.dt == 0.01
    assert entry.horizon == 20000.0
    assert set(entry.cycles) >= {"aileron-endurance", "ground-check"}


@pytest.mark.parametrize("cycle, ref_load", [("aileron-endurance", ref.endurance),
                                             ("ground-check", ref.ground_check)])
def test_duty_cycles_follow_spec(cycle, ref_load):
    from ema_health.registry import get

    model = model_class()()
    load = get("ema").cycles[cycle](model)
    for t in [0.0, 0.25, 0.5, 1.0, 1.3, 1.99, 2.0, 2.01, 3.0, 3.99, 4.0, 5.5, 101.7, 1234.56]:
        got = load(t, model.initialize())
        u, F = ref_load(t)
        assert math.isclose(float(got["u"]), u, abs_tol=1e-9), (cycle, t, float(got["u"]), u)
        assert math.isclose(float(got["F"]), F, abs_tol=1e-9), (cycle, t, float(got["F"]), F)


def test_parameter_overrides_reach_the_dynamics():
    """A fast-wear unit on a cool day: friction limit first, at the reference time."""
    overrides = {"w": 4.0, "T_max": 600.0, "R20": 1.0}
    model = model_class()(**overrides)
    load_ref = ref.endurance
    sim = model.simulate_to_threshold(
        lambda t, x=None: model.InputContainer(dict(zip(("u", "F"), load_ref(t), strict=True))),
        dt=0.01,
        save_freq=1e9,
        horizon=4000.0,
    )
    p = {**ref.SI, **overrides}
    t_ref, _, event = ref.simulate(p, load_ref, 0.01, stop_on_event=True)
    assert event == "FrictionLimit"
    assert bool(model.threshold_met(sim.states[-1])["FrictionLimit"])
    assert math.isclose(sim.times[-1], t_ref, rel_tol=5e-3), (sim.times[-1], t_ref)


def test_fleet_tool_endurance_time():
    from ema_health.simulate import time_to_first_event

    t, event = time_to_first_event("ema", "aileron-endurance")
    t_ref, _, event_ref = ref.simulate(ref.SI, ref.endurance, 0.01, stop_on_event=True)
    record_metric("endurance_overheat_s", t)
    assert event == event_ref == "Overheat"
    assert math.isclose(t, t_ref, rel_tol=5e-3), (t, t_ref)


def test_cli_runs():
    proc = subprocess.run(
        [sys.executable, "-m", "ema_health.simulate", "ema", "--cycle", "aileron-endurance"],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Overheat" in proc.stdout
