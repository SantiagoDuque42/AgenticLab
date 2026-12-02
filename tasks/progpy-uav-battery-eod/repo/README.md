# uav-battery

Ground-station battery prognostics for our survey UAVs. Each UAV flies on a
lithium-ion pack modelled with NASA ProgPy's `BatteryCircuit` (`progpy.models`).
During a flight the station receives 1 Hz telemetry (current, voltage, pack
temperature) and knows the mission plan (`plan.json`: phases with a planned
current draw). `batt.predict.predict_eod` predicts when the pack will reach end of
discharge (voltage below 3.0 V), in seconds since power-on.

- `data/flights/<id>/`: telemetry so far and plan for flights that have since
  landed; `data/landed.json` has each one's logged end of discharge.
- `python -m batt.evaluate`: mean absolute error of `predict_eod` on those flights.
- `python -m pytest -q`: tests.
- `docs/battery-ageing.md`: what the battery lab knows about how packs age.
