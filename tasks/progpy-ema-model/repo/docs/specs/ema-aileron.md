# EMA-07: aileron electromechanical actuator, thermal and wear model

Owner: reliability engineering. Status: approved, **not implemented yet**.
Registry name: `ema`. Validated integration step: dt = 0.01 s. Simulation
horizon for the fleet tooling: 20 000 s.

The aileron EMA is a brushed DC motor driving a ball screw. The rod moves the
surface against a centering stiffness (hinge + aerodynamic) and an external load.
We model it quasi-statically: rod inertia and winding inductance are neglected
(their time constants are far below dt), so rod velocity and motor current follow
algebraically from the state and the inputs. Two slow processes are tracked:
winding heating and ball-screw wear, which raises viscous friction.

## Interface

| kind   | name          | unit  | meaning                                                   |
|--------|---------------|-------|-----------------------------------------------------------|
| input  | u             | V     | motor terminal voltage commanded by the controller        |
| input  | F             | N     | external load on the rod; positive F pushes the rod *in*  |
| state  | x             | m     | rod extension from neutral (positive = extended)          |
| state  | T             | K     | winding temperature                                       |
| state  | c             | N·s/m | viscous friction coefficient of the ball screw            |
| output | x             | m     | rod position (LVDT)                                       |
| output | T             | K     | winding temperature (embedded RTD)                        |
| event  | Overheat      | –     | winding reaches its insulation-class limit                |
| event  | FrictionLimit | –     | ball-screw friction reaches its wear limit                |

The model class is `AileronEMA` in `ema_health/models/aileron_ema.py`, exported
from `ema_health.models`.

## Parameters (datasheet units; the model's parameters are SI, same names)

| name   | value   | unit               | meaning                                       |
|--------|---------|--------------------|-----------------------------------------------|
| Kt     | 40      | N/A                | force constant (= back-EMF constant, V·s/m)    |
| R20    | 1200    | mΩ                 | winding resistance at 20 °C                   |
| alpha  | 0.00393 | 1/K                | temperature coefficient of copper resistance  |
| k      | 20      | N/mm               | centering stiffness seen by the rod           |
| c0     | 0.8     | N·s/mm             | friction coefficient of a new ball screw      |
| c_max  | 1.6     | N·s/mm             | friction wear limit (FrictionLimit)           |
| w      | 50      | N·s/mm per MJ      | wear coefficient: friction gained per energy dissipated in friction |
| C_th   | 450     | J/K                | winding thermal capacitance                   |
| R_th   | 1.8     | K/W                | winding-to-ambient thermal resistance         |
| T_amb  | 15      | °C                 | ambient (ISA sea level)                       |
| T_max  | 155     | °C                 | insulation class F limit (Overheat)           |

Initial state: x = 0, T = T_amb, c = c0. Instantiating the model with a different
`T_amb` or `c0` keyword does not need to move the initial state with it.

## Equations

Winding resistance at the current temperature (T in K; 293.15 K = 20 °C):

    R = R20 · (1 + alpha · (T − 293.15))

Rod velocity (force balance with back-EMF; Kt²/R is the electrical damping):

    v = (Kt · u / R − F − k · x) / (c + Kt² / R)

Motor current:

    i = (u − Kt · v) / R

State derivatives:

    dx/dt = v
    dT/dt = (i² · R − (T − T_amb) / R_th) / C_th
    dc/dt = w · c · v²          (c · v² is the power dissipated in friction, W)

Outputs: x and T, as above.

Event states (1 = healthy, 0 = event reached), clipped to [0, 1]:

    Overheat:      (T_max − T) / (T_max − T_amb)
    FrictionLimit: (c_max − c) / (c_max − c0)

An event's threshold is met when T ≥ T_max, respectively c ≥ c_max.

## Duty cycles

Register both under the `ema` entry:

- `aileron-endurance` (qualification endurance test): u = 18 V · sin(2π · 0.5 Hz · t),
  F = 150 N · sin(2π · 0.5 Hz · t) + 50 N.
- `ground-check` (pre-flight built-in test): a 0.25 Hz square wave between +6 V and
  −6 V, starting at +6 V at t = 0 (u = +6 V for 0 ≤ t mod 4 s < 2 s, else −6 V), and F = 0.

## Acceptance

Reliability engineering will compare the model's states against their reference
implementation for arbitrary inputs and parameter overrides, using the validated
dt and ProgPy's default integration, and check the time of each event.
