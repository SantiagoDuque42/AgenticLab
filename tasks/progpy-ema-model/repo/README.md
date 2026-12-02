# ema-health

Health models for the flight-control actuators of our UAV fleet, built on NASA's
ProgPy (`progpy`). Each model is a `progpy.PrognosticsModel`; the fleet tooling
looks models up in `ema_health/registry.py` and drives them with the duty cycles
there.

- `python -m ema_health.simulate <model> --cycle <cycle>`: simulate a model under a
  duty cycle until its first event and print the time and the event.
- `python -m pytest -q`: tests.

## Conventions

- Model parameters, states, inputs and outputs are SI (m, N, s, K, Ω, J, W).
  Specs and datasheets often use other units; convert where `default_parameters`
  is defined and keep the datasheet value and unit in a comment.
- Event states are 1.0 for a healthy component and fall to 0.0 when the event's
  threshold is reached, never outside [0, 1].
- Every model is registered with the integration step (`dt`) it was validated
  with; the fleet tooling always simulates with that step.
- Specs live in `docs/specs/`. A model implements its spec exactly, so that
  reliability engineering can compare it with their own reference implementation.
