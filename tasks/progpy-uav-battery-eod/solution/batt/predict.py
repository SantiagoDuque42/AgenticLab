"""End-of-discharge (EOD) prediction for a pack in flight.

The ground station calls `predict_eod` every time new telemetry arrives and warns
the operator when the predicted EOD gets close to the time needed to return.

Reference solution: identify the pack's ageing from the telemetry so far, then
simulate the rest of the mission plan. Per docs/battery-ageing.md, an aged pack is
the nominal BatteryCircuit with capacity terms scaled by a capacity ratio q and
resistance terms by a factor r; packs may also launch below full charge (soc0).
Those three numbers are fitted by least squares on the measured voltage.
"""

import warnings

import numpy as np
from progpy.models import BatteryCircuit
from scipy.optimize import least_squares

from batt.data import Flight

warnings.filterwarnings("ignore", category=SyntaxWarning)

CAPACITY_SCALED = ["qMax", "CMax", "Cbp0", "Cbp1", "Cbp2", "Cbp3"]
RESISTANCE_SCALED = ["Rs", "Rcp0"]


def pack_model(q: float, r: float, soc0: float) -> BatteryCircuit:
    model = BatteryCircuit()
    p = model.parameters
    for name in CAPACITY_SCALED:
        p[name] *= q
    for name in RESISTANCE_SCALED:
        p[name] *= r
    p["x0"] = {"tb": p["Ta"], "qb": p["qMax"] - (1 - soc0) * p["CMax"], "qcp": 0.0, "qcs": 0.0}
    return model


def _measured_current_load(flight: Flight, model: BatteryCircuit):
    """Replay the measured current (1 Hz) while there is telemetry, then follow the plan."""
    times, amps = flight.telemetry["time_s"], flight.telemetry["current_a"]

    def load(t, x=None):
        if t <= times[-1]:
            return model.InputContainer({"i": float(np.interp(t, times, amps))})
        return model.InputContainer({"i": flight.planned_current(t)})

    return load


def fit_pack(flight: Flight) -> np.ndarray:
    times, volts = flight.telemetry["time_s"], flight.telemetry["voltage_v"]

    def residuals(theta):
        model = pack_model(*theta)
        sim = model.simulate_to(
            times[-1], _measured_current_load(flight, model), dt=1.0, save_freq=1.0
        )
        v = np.array([z["v"] for z in sim.outputs])
        v = np.interp(times, np.array(sim.times), v)
        return v - volts

    fit = least_squares(
        residuals, x0=[0.85, 1.3, 0.92], bounds=([0.5, 0.8, 0.6], [1.1, 2.5, 1.0]), diff_step=1e-3
    )
    return fit.x


def predict_eod(flight: Flight) -> float:
    """Predicted time of end of discharge (v < 3.0 V), seconds since power-on."""
    model = pack_model(*fit_pack(flight))
    result = model.simulate_to_threshold(
        _measured_current_load(flight, model), dt=1.0, save_freq=1e9, horizon=20000
    )
    return float(result.times[-1])
