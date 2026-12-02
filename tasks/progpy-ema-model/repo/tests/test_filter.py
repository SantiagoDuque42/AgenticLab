import numpy as np

from ema_health.models import HydraulicFilter
from ema_health.simulate import time_to_first_event


def test_filter_starts_healthy():
    model = HydraulicFilter()
    x0 = model.initialize()
    assert model.event_state(x0)["Bypass"] == 1.0
    assert not model.threshold_met(x0)["Bypass"]


def test_clean_filter_pressure_drop_is_0_2_bar():
    model = HydraulicFilter()
    dp = model.output(model.initialize())["dp"]
    assert np.isclose(dp, 0.2e5, rtol=1e-6)


def test_dirtier_oil_clogs_sooner():
    t_nominal, event = time_to_first_event("filter", "continuous")
    t_dirty, _ = time_to_first_event("filter", "continuous", conc=1.0e-5)
    assert event == "Bypass"
    assert t_dirty < t_nominal
