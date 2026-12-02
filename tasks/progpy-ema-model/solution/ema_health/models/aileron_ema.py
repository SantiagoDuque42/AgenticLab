"""Aileron electromechanical actuator, thermal and wear model, spec docs/specs/ema-aileron.md."""

import numpy as np
from progpy import PrognosticsModel

C_TO_K = 273.15
T_REF = 293.15  # 20 degC, where R20 is specified


class AileronEMA(PrognosticsModel):
    """Brushed DC motor + ball screw, quasi-static mechanics (EMA-07).

    Inputs:  u  motor terminal voltage (V); F  external rod load, positive pushes in (N)
    States:  x  rod extension (m); T  winding temperature (K); c  friction coefficient (N*s/m)
    Outputs: x  rod position (m); T  winding temperature (K)
    Events:  Overheat (T >= T_max), FrictionLimit (c >= c_max)
    """

    inputs = ["u", "F"]
    states = ["x", "T", "c"]
    outputs = ["x", "T"]
    events = ["Overheat", "FrictionLimit"]

    default_parameters = {
        "Kt": 40.0,  # 40 N/A
        "R20": 1.2,  # 1200 mOhm
        "alpha": 0.00393,  # 1/K
        "k": 2.0e4,  # 20 N/mm
        "c0": 800.0,  # 0.8 N*s/mm
        "c_max": 1600.0,  # 1.6 N*s/mm
        "w": 0.05,  # 50 N*s/mm per MJ = 50e3 N*s/m / 1e6 J
        "C_th": 450.0,  # J/K
        "R_th": 1.8,  # K/W
        "T_amb": 15.0 + C_TO_K,  # 15 degC
        "T_max": 155.0 + C_TO_K,  # 155 degC
        "x0": {"x": 0.0, "T": 15.0 + C_TO_K, "c": 800.0},
    }

    def _velocity_current(self, x, u):
        p = self.parameters
        R = p["R20"] * (1.0 + p["alpha"] * (x["T"] - T_REF))
        v = (p["Kt"] * u["u"] / R - u["F"] - p["k"] * x["x"]) / (x["c"] + p["Kt"] ** 2 / R)
        i = (u["u"] - p["Kt"] * v) / R
        return v, i, R

    def dx(self, x, u):
        p = self.parameters
        v, i, R = self._velocity_current(x, u)
        return self.StateContainer(
            {
                "x": v,
                "T": (i * i * R - (x["T"] - p["T_amb"]) / p["R_th"]) / p["C_th"],
                "c": p["w"] * x["c"] * v * v,
            }
        )

    def output(self, x):
        return self.OutputContainer({"x": x["x"], "T": x["T"]})

    def event_state(self, x) -> dict:
        p = self.parameters
        return {
            "Overheat": np.clip((p["T_max"] - x["T"]) / (p["T_max"] - p["T_amb"]), 0.0, 1.0),
            "FrictionLimit": np.clip((p["c_max"] - x["c"]) / (p["c_max"] - p["c0"]), 0.0, 1.0),
        }

    def threshold_met(self, x) -> dict:
        p = self.parameters
        return {"Overheat": x["T"] >= p["T_max"], "FrictionLimit": x["c"] >= p["c_max"]}
