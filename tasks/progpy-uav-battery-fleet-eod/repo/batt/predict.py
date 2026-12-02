"""End-of-discharge (EOD) prediction for a pack in flight.

The ground station calls `predict_eod` every time new telemetry arrives and warns
the operator when the predicted EOD gets close to the time needed to return.
"""

import warnings

from progpy.models import BatteryCircuit

from batt.data import Flight

warnings.filterwarnings("ignore", category=SyntaxWarning)


def predict_eod(flight: Flight) -> float:
    """Predicted time of end of discharge (v < 3.0 V), seconds since power-on."""
    model = BatteryCircuit()

    def load(t, x=None):
        return model.InputContainer({"i": flight.planned_current(t)})

    result = model.simulate_to_threshold(load, dt=1.0, save_freq=1e9, horizon=20000)
    return float(result.times[-1])
