"""Models the fleet tooling knows about, with their duty cycles.

A duty cycle is a function `cycle(model) -> load(t, x=None)`; the returned load
function gives the model's inputs at time t, as ProgPy's simulate_to* expect.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from progpy import PrognosticsModel

from ema_health.models import HydraulicFilter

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


REGISTRY: dict[str, Entry] = {
    "filter": Entry(
        HydraulicFilter,
        dt=60.0,
        horizon=5.0e7,
        cycles={"continuous": filter_continuous, "sortie": filter_sortie},
    ),
}


def get(name: str) -> Entry:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; known: {sorted(REGISTRY)}") from None


__all__ = ["REGISTRY", "Entry", "get"]
