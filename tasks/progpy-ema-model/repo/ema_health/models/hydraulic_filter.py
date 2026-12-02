"""Hydraulic return-line filter clogging, spec docs/specs/hydraulic-filter.md."""

import numpy as np
from progpy import PrognosticsModel

C_TO_K = 273.15


def _rated_dp(params: dict) -> dict:
    """Derived parameter: pressure drop of a clean filter at rated flow (Pa)."""
    return {"dp_clean_rated": params["r_clean"] * params["Q_rated"]}


class HydraulicFilter(PrognosticsModel):
    """Return-line filter of the actuator hydraulic power unit.

    Inputs:  Q   flow through the filter (m^3/s)
    States:  m   contaminant mass captured by the element (kg)
    Outputs: dp  pressure drop across the element (Pa)
    Events:  Bypass  pressure drop at rated flow reaches the bypass valve setting
    """

    inputs = ["Q"]
    states = ["m"]
    outputs = ["dp"]
    events = ["Bypass"]

    default_parameters = {
        "conc": 5.0e-6,  # inflow contamination, 5 ug/L
        "beta": 0.98,  # capture efficiency (beta_10 = 50)
        "r_clean": 1.2e8,  # clean element resistance, 0.2 bar at rated flow (Pa*s/m^3)
        "r_clog": 2.5e12,  # resistance added per kg captured (Pa*s/m^3/kg)
        "Q_rated": 1.0e-3 / 60 * 10,  # 10 L/min
        "dp_bypass": 3.5e5,  # 3.5 bar
        "x0": {"m": 0.0},
    }

    param_callbacks = {"r_clean": [_rated_dp], "Q_rated": [_rated_dp]}

    state_limits = {"m": (0.0, np.inf)}

    def dx(self, x, u):
        p = self.parameters
        return self.StateContainer({"m": p["beta"] * p["conc"] * u["Q"]})

    def output(self, x):
        p = self.parameters
        # The sensor reads at rated flow during the built-in test.
        return self.OutputContainer({"dp": (p["r_clean"] + p["r_clog"] * x["m"]) * p["Q_rated"]})

    def _dp_rated(self, x):
        p = self.parameters
        return p["dp_clean_rated"] + p["r_clog"] * x["m"] * p["Q_rated"]

    def event_state(self, x) -> dict:
        p = self.parameters
        margin = (p["dp_bypass"] - self._dp_rated(x)) / (p["dp_bypass"] - p["dp_clean_rated"])
        return {"Bypass": np.clip(margin, 0.0, 1.0)}

    def threshold_met(self, x) -> dict:
        return {"Bypass": self._dp_rated(x) >= self.parameters["dp_bypass"]}
