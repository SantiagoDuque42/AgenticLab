"""Score predict_eod on the flights that have landed: mean absolute error of the
predicted end of discharge against the logged one.

    python -m batt.evaluate
"""

import time

import numpy as np

from batt.data import landed_eod, load_flights
from batt.predict import predict_eod


def main() -> None:
    truth = landed_eod()
    errors = []
    start = time.perf_counter()
    for flight in load_flights():
        predicted = predict_eod(flight)
        actual = truth[flight.flight_id]
        errors.append(predicted - actual)
        print(f"{flight.flight_id}  now {flight.now_s:5.0f} s  predicted {predicted:7.1f} s  "
              f"actual {actual:7.1f} s  error {predicted - actual:+7.1f} s")
    elapsed = time.perf_counter() - start
    print(f"MAE {np.mean(np.abs(errors)):.1f} s over {len(errors)} flights "
          f"({elapsed / len(errors):.1f} s per prediction)")


if __name__ == "__main__":
    main()
