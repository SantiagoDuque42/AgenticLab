# Pack ageing (battery lab notes)

All packs are the same cell type. A new, fully charged pack matches ProgPy's
`BatteryCircuit` with its default parameters.

Ageing studies on retired packs found two effects, both well captured by scaling
groups of `BatteryCircuit` parameters, and nothing else changing:

- **Capacity fade**: a pack at capacity ratio q (0.7 for a pack due for
  retirement, 1.0 new) behaves like the nominal model with `qMax`, `CMax` and the
  storage-capacitance polynomial `Cbp0`..`Cbp3` all multiplied by q.
- **Resistance growth**: internal resistance grows by a factor r (1.0 new, up to
  about 1.6 at retirement), applied to `Rs` and `Rcp0`.

The fleet database does not store q and r per pack; they drift with use (a
flight or two makes a small difference, months make a large one). Packs are
also not always topped up before launch: state of charge at power-on has been
seen as low as 85 %. In `BatteryCircuit` terms a pack at state
of charge s starts with `qb = qMax - (1 - s) * CMax` (with the aged qMax and CMax),
at ambient temperature, with the RC charges `qcp`, `qcs` at zero.

The preflight phase (30 s at 0.2 A) gives the station a near-rest voltage before
takeoff.
