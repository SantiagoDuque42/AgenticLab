"""End-of-discharge (EOD) prediction for a pack in flight.

The ground station calls `predict_eod` every time new telemetry arrives and warns
the operator when the predicted EOD gets close to the time needed to return.

Reference solution. One to three minutes of telemetry can't separate capacity fade
from resistance growth from a low launch charge (the free three-parameter fit is
off by ~280 s here). The pack's earlier flights can: each ran to end of discharge.
So: fit the pack's capacity ratio q and resistance factor r on its history
(docs/battery-ageing.md gives the parameterisation), extrapolate the per-flight
drift, then fit only the launch state of charge on the live telemetry, and simulate
the rest of the plan.
"""

import warnings
from functools import lru_cache

import numpy as np
from progpy.models import BatteryCircuit
from scipy.optimize import least_squares

from batt.data import Flight, load_pack_history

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


def _simulate(p: dict, current, t_end: float | None, x0: dict):
    """BatteryCircuit's equations in plain floats, forward Euler at dt = 1 s with the
    load sampled mid-step, like ProgPy's default. About 50x faster than
    simulate_to (no containers per step), which matters for fitting.
    Returns (times, volts), stopping at t_end or when v < VEOD."""
    Cs, Ccp, Rs, CMax, qMax = p["Cs"], p["Ccp"], p["Rs"], p["CMax"], p["qMax"]
    b0, b1, b2, b3 = p["Cbp0"], p["Cbp1"], p["Cbp2"], p["Cbp3"]
    r0, r1, r2, Rp, VEOD = p["Rcp0"], p["Rcp1"], p["Rcp2"], p["Rp"], p["VEOD"]
    qb, qcp, qcs = x0["qb"], x0["qcp"], x0["qcs"]
    t, times, volts = 0.0, [0.0], []

    def voltage(qb, qcp, qcs):
        soc = (CMax - qMax + qb) / CMax
        cb = b0 * soc**3 + b1 * soc**2 + b2 * soc + b3
        return qb / cb - qcp / Ccp - qcs / Cs, soc

    v, soc = voltage(qb, qcp, qcs)
    volts.append(v)
    while (t_end is None or t < t_end) and t < 20000:
        i = current(t + 0.5)
        vcs, vcp = qcs / Cs, qcp / Ccp
        rcp = r0 + r1 * np.exp(r2 * (1 - soc))
        ib = i + (v) / Rp
        qb, qcp, qcs = max(qb - ib, 0.0), qcp + ib - vcp / rcp, qcs + ib - vcs / Rs
        t += 1.0
        v, soc = voltage(qb, qcp, qcs)
        times.append(t)
        volts.append(v)
        if t_end is None and v < VEOD:
            break
    return np.array(times), np.array(volts)


def _current(flight: Flight):
    times, amps = flight.telemetry["time_s"], flight.telemetry["current_a"]

    def current(t):
        if t <= times[-1]:
            return float(np.interp(t, times, amps))
        return flight.planned_current(t)

    return current


def _load(flight: Flight, model: BatteryCircuit):
    """Measured current while there is telemetry, then the plan."""
    times, amps = flight.telemetry["time_s"], flight.telemetry["current_a"]

    def load(t, x=None):
        if t <= times[-1]:
            return model.InputContainer({"i": float(np.interp(t, times, amps))})
        return model.InputContainer({"i": flight.planned_current(t)})

    return load


def _fit(flight: Flight, free: list[str], fixed: dict, x0: dict) -> dict:
    times, volts = flight.telemetry["time_s"], flight.telemetry["voltage_v"]
    lo, hi = {"q": 0.5, "r": 0.8, "s": 0.6}, {"q": 1.1, "r": 2.5, "s": 1.0}

    def params(theta):
        return {**fixed, **dict(zip(free, theta, strict=True))}

    current = _current(flight)

    def residuals(theta):
        p = params(theta)
        model = pack_model(p["q"], p["r"], p["s"])
        t, v = _simulate(model.parameters, current, times[-1], model.parameters["x0"])
        return np.interp(times, t, v) - volts

    fit = least_squares(
        residuals,
        x0=[x0[k] for k in free],
        bounds=([lo[k] for k in free], [hi[k] for k in free]),
        diff_step=1e-3,
    )
    return params(fit.x)


@lru_cache(maxsize=256)
def pack_ageing(pack_id: str) -> tuple[float, float]:
    """(q, r) expected for the pack's next flight, from its history."""
    fits = [
        _fit(h, ["q", "r", "s"], {}, {"q": 0.85, "r": 1.3, "s": 0.97})
        for h in load_pack_history(pack_id)
    ]
    if not fits:
        return 0.85, 1.3  # fleet middle
    q, r = fits[-1]["q"], fits[-1]["r"]
    if len(fits) >= 2:  # one more flight's worth of drift
        q += fits[-1]["q"] - fits[-2]["q"]
        r += fits[-1]["r"] - fits[-2]["r"]
    return q, r


def predict_eod(flight: Flight) -> float:
    """Predicted time of end of discharge (v < 3.0 V), seconds since power-on."""
    q, r = pack_ageing(flight.pack_id)
    s = _fit(flight, ["s"], {"q": q, "r": r}, {"s": 0.92})["s"]
    model = pack_model(q, r, s)
    result = model.simulate_to_threshold(
        _load(flight, model), dt=1.0, save_freq=1e9, horizon=20000
    )
    return float(result.times[-1])
