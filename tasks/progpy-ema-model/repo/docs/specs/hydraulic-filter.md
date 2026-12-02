# HF-02: return-line filter clogging model

Owner: reliability engineering. Status: approved, implemented in
`ema_health/models/hydraulic_filter.py` (registry name `filter`, dt = 60 s).

## Interface

| kind   | name | unit  | meaning                                  |
|--------|------|-------|------------------------------------------|
| input  | Q    | m³/s  | flow through the filter                  |
| state  | m    | kg    | contaminant mass captured by the element |
| output | dp   | Pa    | pressure drop at rated flow (BIT sensor) |
| event  | Bypass | –   | rated-flow pressure drop reaches the bypass setting |

## Parameters (datasheet units)

| name      | value | unit          |
|-----------|-------|---------------|
| conc      | 5     | µg/L          |
| beta      | 0.98  | –             |
| r_clean   | 1.2e8 | Pa·s/m³       |
| r_clog    | 2.5e12| Pa·s/m³ per kg|
| Q_rated   | 10    | L/min         |
| dp_bypass | 3.5   | bar           |

## Equations

    dm/dt = beta · conc · Q
    dp    = (r_clean + r_clog · m) · Q_rated
    event_state(Bypass) = clip((dp_bypass − dp) / (dp_bypass − r_clean · Q_rated), 0, 1)
    Bypass when dp ≥ dp_bypass

## Duty cycles

- `continuous`: Q = Q_rated.
- `sortie`: repeating 2.5 h: 2 h at 0.6 · Q_rated, then 30 min at Q_rated.
