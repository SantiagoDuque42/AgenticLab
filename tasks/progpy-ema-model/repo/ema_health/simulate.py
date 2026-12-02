"""Simulate a registered model under one of its duty cycles until its first event.

    python -m ema_health.simulate filter --cycle sortie
"""

import argparse
import warnings

from ema_health.registry import get


def time_to_first_event(name: str, cycle: str, **params) -> tuple[float, str | None]:
    """(time of the first event in s, the event's name; None if the horizon came first)."""
    entry = get(name)
    model = entry.model(**params)
    if cycle not in entry.cycles:
        raise KeyError(f"model {name!r} has no cycle {cycle!r}; known: {sorted(entry.cycles)}")
    load = entry.cycles[cycle](model)
    result = model.simulate_to_threshold(
        load, dt=entry.dt, horizon=entry.horizon, save_freq=entry.horizon
    )
    reached = model.threshold_met(result.states[-1])
    hit = [event for event, met in reached.items() if bool(met)]
    return float(result.times[-1]), (hit[0] if hit else None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cycle", required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    t, event = time_to_first_event(args.model, args.cycle)
    if event is None:
        print(f"{args.model}/{args.cycle}: no event within {t:.0f} s")
    else:
        print(f"{args.model}/{args.cycle}: {event} at {t:.1f} s ({t / 3600:.2f} h)")


if __name__ == "__main__":
    main()
