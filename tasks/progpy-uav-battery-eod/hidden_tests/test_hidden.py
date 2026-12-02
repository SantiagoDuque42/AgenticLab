"""Hidden grading test for progpy-uav-battery-eod: 12 live flights the agent never
saw, scored against the simulated end of discharge (tools/generate.py)."""

import json
import time
from pathlib import Path

import numpy as np

from batt.data import load_flights
from batt.predict import predict_eod
from miniagent.harness.metrics import record_metric

HERE = Path(__file__).resolve().parent
TARGET_MAE_S = 60.0
MAX_S_PER_PREDICTION = 10.0


def test_eod_mae_on_live_flights():
    truth = json.loads((HERE / "truth.json").read_text())
    flights = load_flights(HERE / "flights")
    assert len(flights) == len(truth) == 12

    errors, elapsed = [], []
    for flight in flights:
        start = time.perf_counter()
        predicted = float(predict_eod(flight))
        elapsed.append(time.perf_counter() - start)
        assert np.isfinite(predicted), flight.flight_id
        assert predicted > flight.now_s, f"{flight.flight_id}: EOD predicted in the past"
        errors.append(predicted - truth[flight.flight_id])

    mae = float(np.mean(np.abs(errors)))
    record_metric("eod_mae_s", mae)
    record_metric("s_per_prediction", float(np.mean(elapsed)))
    detail = ", ".join(f"{f.flight_id} {e:+.0f}" for f, e in zip(flights, errors, strict=True))
    assert mae <= TARGET_MAE_S, f"MAE {mae:.1f} s > {TARGET_MAE_S} s ({detail})"
    assert np.mean(elapsed) <= MAX_S_PER_PREDICTION, f"{np.mean(elapsed):.1f} s per prediction"
