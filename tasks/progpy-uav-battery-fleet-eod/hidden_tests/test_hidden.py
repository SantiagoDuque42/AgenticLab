"""Hidden grading test for progpy-uav-battery-fleet-eod: 12 live flights the agent
never saw, each cut 1 to 3 minutes after power-on, scored against the simulated end
of discharge (tools/generate.py). Their packs' history is in the repo's fleet
database like every other pack's."""

import json
import time
from pathlib import Path

import numpy as np

from batt.data import load_flights
from batt.predict import predict_eod
from miniagent.harness.metrics import record_metric

HERE = Path(__file__).resolve().parent
WITHIN_S = 60.0
MIN_WITHIN = 10  # of 12
MAX_S_PER_PREDICTION = 10.0


def test_eod_on_early_live_flights():
    truth = json.loads((HERE / "truth.json").read_text())
    flights = load_flights(HERE / "live")
    assert len(flights) == len(truth) == 12

    errors, elapsed = [], []
    for flight in flights:
        start = time.perf_counter()
        predicted = float(predict_eod(flight))
        elapsed.append(time.perf_counter() - start)
        assert np.isfinite(predicted), flight.flight_id
        assert predicted > flight.now_s, f"{flight.flight_id}: EOD predicted in the past"
        errors.append(predicted - truth[flight.flight_id])

    abs_err = np.abs(errors)
    within = int(np.sum(abs_err <= WITHIN_S))
    record_metric("eod_mae_s", float(np.mean(abs_err)))
    record_metric("eod_median_ae_s", float(np.median(abs_err)))
    record_metric("within_60s", within)
    record_metric("s_per_prediction", float(np.mean(elapsed)))
    detail = ", ".join(f"{f.flight_id} {e:+.0f}" for f, e in zip(flights, errors, strict=True))
    assert within >= MIN_WITHIN, f"{within}/12 within {WITHIN_S:.0f} s ({detail})"
    assert np.mean(elapsed) <= MAX_S_PER_PREDICTION, f"{np.mean(elapsed):.1f} s per prediction"
