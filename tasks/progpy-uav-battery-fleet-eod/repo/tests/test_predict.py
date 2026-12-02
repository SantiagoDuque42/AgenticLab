import numpy as np

from batt.data import load_flights
from batt.predict import predict_eod


def test_flights_load():
    flights = load_flights()
    assert flights
    for f in flights:
        assert set(f.telemetry) == {"time_s", "current_a", "voltage_v", "temperature_k"}
        assert f.planned_current(0.0) == f.plan[0]["current_a"]


def test_prediction_is_in_the_future():
    flight = load_flights()[0]
    eod = predict_eod(flight)
    assert np.isfinite(eod)
    assert eod > flight.now_s


def test_every_live_flight_has_pack_history():
    from batt.data import load_pack_history

    for f in load_flights():
        history = load_pack_history(f.pack_id)
        assert history and all(h.pack_id == f.pack_id for h in history)
