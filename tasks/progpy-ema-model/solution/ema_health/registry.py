"""Models the fleet tooling knows about, with their duty cycles.

A duty cycle is a function `cycle(model) -> load(t, x=None)`; the returned load
function gives the model's inputs at time t, as ProgPy's simulate_to* expect.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from progpy import PrognosticsModel

from ema_health.models import AileronEMA, HydraulicFilter

DutyCycle = Callable[[PrognosticsModel], Callable]


@dataclass(frozen=True)
class Entry:
    model: type[PrognosticsModel]
    dt: float  # integration step the model was validated with (s)
    horizon: float  # longest simulation the tooling runs (s)
    cycles: dict[str, DutyCycle] = field(default_factory=dict)


def filter_continuous(model):
    """Ground power unit running continuously at rated flow."""
    q = model.parameters["Q_rated"]
    return lambda t, x=None: model.InputContainer({"Q": q})


def filter_sortie(model):
    """Two hours at 60 % of rated flow, then 30 min at rated flow (climb/landing)."""
    q = model.parameters["Q_rated"]

    def load(t, x=None):
        phase = t % 9000.0
        return model.InputContainer({"Q": q if phase >= 7200.0 else 0.6 * q})

    return load


def ema_aileron_endurance(model):
    """EMA-07 qualification endurance test: 18 V / 0.5 Hz sine, in-phase aero load."""
    omega = 2.0 * np.pi * 0.5

    def load(t, x=None):
        s = np.sin(omega * t)
        return model.InputContainer({"u": 18.0 * s, "F": 150.0 * s + 50.0})

    return load


def ema_ground_check(model):
    """EMA-07 pre-flight BIT: +/-6 V square wave at 0.25 Hz, starting high, no load."""

    def load(t, x=None):
        return model.InputContainer({"u": 6.0 if (t % 4.0) < 2.0 else -6.0, "F": 0.0})

    return load


REGISTRY: dict[str, Entry] = {
    "filter": Entry(
        HydraulicFilter,
        dt=60.0,
        horizon=5.0e7,
        cycles={"continuous": filter_continuous, "sortie": filter_sortie},
    ),
    "ema": Entry(
        AileronEMA,
        dt=0.01,
        horizon=20000.0,
        cycles={"aileron-endurance": ema_aileron_endurance, "ground-check": ema_ground_check},
    ),
}


def get(name: str) -> Entry:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}") from None


__all__ = ["REGISTRY", "Entry", "get"]
