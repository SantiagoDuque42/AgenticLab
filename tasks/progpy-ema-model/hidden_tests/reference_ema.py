"""Reliability engineering's reference implementation of EMA-07, written apart from
the repo's conventions on purpose: plain functions over plain floats."""

import math

SI = {
    "Kt": 40.0,
    "R20": 1.2,
    "alpha": 0.00393,
    "k": 20.0e3,
    "c0": 0.8e3,
    "c_max": 1.6e3,
    "w": 50.0e3 / 1.0e6,
    "C_th": 450.0,
    "R_th": 1.8,
    "T_amb": 288.15,
    "T_max": 428.15,
}
X0 = {"x": 0.0, "T": 288.15, "c": 800.0}


def derivatives(p, x, T, c, u, F):
    R = p["R20"] * (1.0 + p["alpha"] * (T - 293.15))
    v = (p["Kt"] * u / R - F - p["k"] * x) / (c + p["Kt"] ** 2 / R)
    i = (u - p["Kt"] * v) / R
    return v, (i * i * R - (T - p["T_amb"]) / p["R_th"]) / p["C_th"], p["w"] * c * v * v


def event_states(p, T, c):
    def clip(a):
        return min(1.0, max(0.0, a))

    return {
        "Overheat": clip((p["T_max"] - T) / (p["T_max"] - p["T_amb"])),
        "FrictionLimit": clip((p["c_max"] - c) / (p["c_max"] - p["c0"])),
    }


def endurance(t):
    s = math.sin(2 * math.pi * 0.5 * t)
    return 18.0 * s, 150.0 * s + 50.0


def ground_check(t):
    return (6.0 if (t % 4.0) < 2.0 else -6.0), 0.0


def simulate(p, load, dt, t_end=math.inf, stop_on_event=False, x0=X0):
    """Forward Euler with the load sampled mid-step, stepping while t < t_end, the
    same scheme as ProgPy's default for continuous models.
    Returns (time, (x, T, c), first event or None)."""
    x, T, c = x0["x"], x0["T"], x0["c"]
    t = 0.0
    while t < t_end:
        u, F = load(t + dt / 2)
        dxdt, dTdt, dcdt = derivatives(p, x, T, c, u, F)
        x, T, c = x + dxdt * dt, T + dTdt * dt, c + dcdt * dt
        t += dt
        if stop_on_event:
            if T >= p["T_max"]:
                return t, (x, T, c), "Overheat"
            if c >= p["c_max"]:
                return t, (x, T, c), "FrictionLimit"
    return t, (x, T, c), None
