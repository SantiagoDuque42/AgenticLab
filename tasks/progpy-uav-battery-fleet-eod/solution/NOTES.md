# What was tried (reference solution)

Snapshots end 60 to 180 s after power-on: preflight, takeoff and a little cruise.

| approach                                                              | validation | hidden          |
|-----------------------------------------------------------------------|------------|-----------------|
| starting point: nominal new pack, full charge                         | MAE 663 s  | fails           |
| fit q, r and launch charge on the live snapshot alone (easy task's way)| 1/12 within 60 s, MAE 402 s | 0/12, MAE 486 s |
| fit q, r on the pack's two past flights (full discharges), extrapolate one flight of drift; fit only the launch charge on the snapshot | 10/12 within 60 s, MAE 50 s | 12/12, MAE 6 s |

The two validation misses are real physics, not fitting noise: with a low launch
charge, a high-current climb phase can pull the voltage under 3.0 V briefly long
before the pack is empty, so EOD jumps by ~500 s across a 1 % change in charge.
That is why the bar counts flights within 60 s instead of using the mean.

Fitting uses a plain-float copy of BatteryCircuit's voltage equations (matches
ProgPy to 1e-15, ~30x faster); ProgPy's per-step containers made each pack fit
take 20 to 70 s.
