# What was tried (reference solution)

| approach                                                          | validation MAE |
|-------------------------------------------------------------------|----------------|
| starting point: nominal new pack, full charge, plan from t = 0    |          850 s |
| fit launch state of charge only (nominal q, r)                    |          182 s |
| fit state of charge + resistance factor r                         |          485 s |
| fit state of charge + capacity ratio q                            |          669 s |
| fit q, r and state of charge together (least squares on voltage)  |           14 s |

The last one replays the measured current while there is telemetry, then the plan,
and takes about 1.6 s per prediction.
