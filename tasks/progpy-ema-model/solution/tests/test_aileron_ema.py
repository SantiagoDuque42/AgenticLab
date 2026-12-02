import numpy as np

from ema_health.models import AileronEMA
from ema_health.registry import get
from ema_health.simulate import time_to_first_event


def test_starts_healthy_at_ambient():
    model = AileronEMA()
    x0 = model.initialize()
    assert np.isclose(x0["T"], 288.15)
    assert model.event_state(x0) == {"Overheat": 1.0, "FrictionLimit": 1.0}


def test_stall_current_heats_the_winding():
    model = AileronEMA()
    x0 = model.initialize()
    # Rod held at neutral by a load equal to the stall force: v = 0, i = u / R.
    R = 1.2 * (1 + 0.00393 * (288.15 - 293.15))
    dx = model.dx(x0, model.InputContainer({"u": 12.0, "F": 40.0 * 12.0 / R}))
    assert np.isclose(dx["x"], 0.0, atol=1e-12)
    assert np.isclose(dx["T"], (12.0 / R) ** 2 * R / 450.0)
    assert dx["c"] == 0.0


def test_endurance_test_overheats():
    t, event = time_to_first_event("ema", "aileron-endurance")
    assert event == "Overheat"
    assert 600 < t < 3600


def test_cycles_registered():
    assert set(get("ema").cycles) == {"aileron-endurance", "ground-check"}
