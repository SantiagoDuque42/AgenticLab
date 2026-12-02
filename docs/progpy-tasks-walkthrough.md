# ProgPy benchmark tasks: walkthrough

This PR adds two benchmark tasks built on NASA's ProgPy, the prognostics library
from the NASA Prognostics Center of Excellence (the same group behind C-MAPSS).
They are the "ProgPy tasks" item of Stage 5 in the plan.

| task | what the agent has to do | graded by |
|------|--------------------------|-----------|
| `progpy-ema-model` | turn an engineering spec for an aileron electromechanical actuator into a ProgPy model, register it with its duty cycles in the fleet tooling, add tests | 17 hidden checks against an independent reference implementation of the spec |
| `progpy-uav-battery-eod` | the ground station's battery end-of-discharge predictions are 850 s off; make them accurate for flights in progress | mean absolute error on 12 live flights the agent never sees: 60 s or better, under 10 s per prediction |

Both are tagged `progpy`, so:

```bash
uv sync                                              # installs progpy into the tasks group
uv run miniagent eval --dry-run --tags progpy --repeats 1   # free: plumbing only, both FAIL
uv run --env-file .env miniagent eval --tags progpy --repeats 1 --model claude-haiku-5-5 --label progpy-first
```

The first `eval` with Docker rebuilds the sandbox image (the Dockerfile changed),
which takes a few minutes and several hundred MB more disk than before: see section 4.

They cover two kinds of work the C-MAPSS tasks don't: **spec-to-code with an
unfamiliar library** (task 1) and **model-based prognostics, i.e. system
identification and simulation instead of a learned regressor** (task 2). Together
with the C-MAPSS pair, the agent now has two data-driven and two physics-based
prognostics tasks.

---

## 1. Why ProgPy, and the one rule both tasks share

ProgPy models a component as states that evolve under inputs (`dx(x, u)`),
outputs a sensor would read (`output(x)`), and events with a health measure
between 1 and 0 (`event_state(x)`) and a "it has happened" test
(`threshold_met(x)`). Prediction is simulation: `simulate_to_threshold(load)`
steps the model forward under a future load until an event fires. That is how
NASA and much of aerospace actually do prognostics for batteries, valves, pumps
and actuators, so it is good material for "real work, not toy fixes".

**Rule: no network, and the agent must learn the library from its installed
source.** Benchmark runs have no network, so the agent can't read ProgPy's docs
online. It has to open `site-packages/progpy/prognostics_model.py` and an example
model, which is exactly what you'd do with an unfamiliar internal library. The
prompts say so explicitly ("read its installed source if you need the API"), so a
failure there is a capability gap, not a surprise.

## 2. Task 1: `progpy-ema-model` (spec to model)

### The scenario

The repo `ema_health` holds health models for a UAV fleet's flight-control
actuators. It already has one model, a hydraulic filter clogging model, with its
spec in `docs/specs/hydraulic-filter.md`. Reliability engineering has now approved
spec EMA-07 (`docs/specs/ema-aileron.md`) for the aileron actuator: a DC motor
driving a ball screw, with two failure modes, winding overheating and ball-screw
wear. The agent must:

1. write `AileronEMA` as a `PrognosticsModel`, exported from `ema_health.models`;
2. register it in `ema_health/registry.py` with the validated step (dt = 0.01 s),
   the horizon, and the two duty cycles the spec defines;
3. add tests; and make `python -m ema_health.simulate ema --cycle aileron-endurance`
   work.

### Decision: write a new model, not one ProgPy already ships

ProgPy already contains a centrifugal pump with wear, a pneumatic valve, a DC
motor and batteries. If the task were "add a pump model", the agent could copy
`progpy/models/centrifugal_pump.py` and the task would measure copying. The EMA
combines pieces (motor, thermal, wear) in a way no shipped model does, so the
agent has to understand the API rather than find a template.

### Decision: quasi-static mechanics

A real actuator has rod inertia and winding inductance, with time constants of
milliseconds. Modelling them would force dt ≈ 1e-4 s, and simulating 25 minutes to
overheat would take minutes per run in ProgPy's Python loop. The spec neglects
them (and says why), so velocity and current are algebraic functions of state and
input. The remaining time constants are about 0.1 s (rod position), minutes
(winding temperature) and hours (wear), and dt = 0.01 s simulates the 25-minute
endurance test in about 3 s. This is also a standard engineering simplification,
so the spec reads like a real one.

One consequence the spec has to handle: ProgPy's `output(x)` sees only the state,
not the input, so motor current can't be an output (it depends on the voltage
input). The spec's outputs are rod position and winding temperature only.

### Where the difficulty is (the traps are real-world ones)

- **Datasheet units.** The parameter table is in the units a supplier datasheet
  uses: mΩ, N/mm, N·s/mm, °C, and a wear coefficient in "N·s/mm per MJ". The repo
  convention (README) is SI everywhere, converted where `default_parameters` is
  defined. A model that forgets one conversion is off by 1000 or by 273.15, and
  `test_default_parameters_are_si` names the parameter.
- **Temperature-dependent resistance.** R depends on winding temperature and
  appears in three places (velocity, current, heating). Using R20 in one of them
  gives a model that looks right at room temperature and drifts as it heats.
  `test_derivatives_match_reference_everywhere` samples 200 random operating
  points, including hot windings, so it catches this.
- **Sign conventions.** Positive F pushes the rod in. The tests use both signs.
- **Event states clipped to [0, 1]**, per the repo convention; tested on both
  sides of each threshold.
- **Integration with the tooling**, not just the class: registry entry, dt,
  horizon, two duty cycles (one a square wave whose edges are tested exactly at
  t = 2.0 and 4.0 s), and the CLI.

### How it's graded: an independent reference implementation

`hidden_tests/reference_ema.py` implements EMA-07 the way a reliability engineer
might in a notebook: plain functions over floats, its own Euler loop, no ProgPy.
The hidden tests compare the agent's model against it: interface names, default
parameters, initial state, derivatives at 200 random points, outputs, event states
and thresholds, a 60 s trajectory under an arbitrary two-tone input, registry
entry, both duty cycles, a parameter-override run that ends at the friction limit,
the endurance overheat time, and the CLI. The overheat time is also recorded as a
metric (`endurance_overheat_s`, about 1571 s).

*Why a separate reference and not the solution file:* if the hidden tests imported
`solution/`, a bug in the solution would be a bug in the grader. Two independent
implementations agreeing (they do, to about 1e-12) is evidence both match the spec.

*A detail I had to get right in the reference:* ProgPy's simulation loop samples
the load at the middle of each step (`t + dt/2`, "leapfrog" in its source) and
steps while `t < horizon`. My first reference sampled at `t` and its trajectory
differed by 20 % in rod position. The fix is in the reference, not a looser
tolerance: the trajectory test uses a relative tolerance of 1e-6, so a model that
uses a different integration scheme than the spec's "ProgPy default" fails, as it
should.

*What isn't graded:* the quality of the agent's own tests. Grading test quality
needs mutation testing, which is its own backlog task.

## 3. Task 2: `progpy-uav-battery-eod` (predict end of discharge in flight)

### The scenario

A ground station predicts when each UAV's battery will reach end of discharge
(EOD, voltage below 3.0 V) so operators get a low-battery warning in time to
return. Packs are modelled with ProgPy's `BatteryCircuit`. The station receives
1 Hz telemetry (current, voltage, temperature) and knows the mission plan, a list
of phases with a planned current. `predict_eod(flight)` currently simulates a
brand-new, fully charged pack and ignores the telemetry, so it is always too
optimistic: 850 s mean absolute error on landed flights.

`docs/battery-ageing.md` holds the battery lab's knowledge: capacity fade scales
`qMax`, `CMax` and `Cbp0..3` by a ratio q; resistance growth scales `Rs` and
`Rcp0` by a factor r; packs may launch below full charge. q, r and the launch
charge are not recorded per pack. The agent has to estimate them from the
telemetry so far, then simulate the rest of the plan.

### How the data was made

`tasks/progpy-uav-battery-eod/tools/generate.py` (outside `repo/`, so the agent
never sees it) draws a pack (q in 0.7 to 1.0, r in 1.0 to 1.6, launch charge 85
to 100 %), a random mission plan (preflight, takeoff, then cruise and
loiter/climb phases), simulates the flight to EOD with `BatteryCircuit`, cuts the
telemetry at a random point in the first half of the flight (5 to 15 minutes in),
and adds sensor noise (10 mV, 0.03 A, 0.1 K). 12 flights go to `repo/data/` with
their true EOD (`landed.json`, for `python -m batt.evaluate`), and 12 others with
different seeds go to `hidden_tests/`.

*Why simulated instead of NASA's real battery data:* the grade needs the true EOD
of a flight cut mid-way, under a known future load. Real datasets don't give you
"the future load" and "what would have happened" for the same flight. Simulating
with the same model class the station uses also makes the task fair: a perfect
answer exists.

### Decision: give the ageing model in a doc, not in the prompt

The prompt says "read README.md and docs/battery-ageing.md first", so the
information is there, but the agent still has to connect it: realise the fit is
over three numbers, write a model factory that scales the right parameter groups,
fit to the telemetry, and replay the measured current during the observed part.
Without that doc the task would be guessing my generator, which isn't a skill.

### What works and what doesn't (measured)

| approach | validation MAE |
|----------|----------------|
| starting point: nominal new pack, full charge | 850 s |
| fit launch charge only | 182 s |
| fit launch charge + resistance | 485 s |
| fit launch charge + capacity | 669 s |
| fit capacity, resistance and launch charge together (reference) | 14 s |

On the hidden flights the reference scores 30 s and takes about 1.4 s per
prediction. **The bar is 60 s**, twice the reference's hidden error: fitting all
three is needed, half-measures fail by a wide margin, and there is room for a
different but sound method (for example ProgPy's own `estimate_params`, or a
state estimator with the fitted parameters). The 10 s per prediction limit is a
real constraint (the station reruns it as telemetry arrives) and stops a brute
force grid search over thousands of simulations.

Two partial fits do *worse* than fitting nothing but the charge. Fitting only
resistance, the optimiser explains the voltage sag of a low-capacity pack with
extra resistance and gets the remaining time badly wrong. That is a nice thing
for an agent to discover and write in its notes.

## 4. Dependency and sandbox changes

- `pyproject.toml`: `progpy>=1.9,<2` added to the `tasks` group (grading runs on
  the host, in miniagent's environment, so the host needs it too). It pulls in
  scipy, pandas, matplotlib, filterpy and fastdtw. `uv sync` installs them.
- `docker/Dockerfile`: the same `progpy>=1.9,<2` in the image. My test build
  of the image (without git and ripgrep) came to about 800 MB, several hundred MB
  more than with numpy alone. That's a one-off build and disk cost, no API cost. Kept in step with pyproject on purpose: grading on the host and the
  agent's runs in the container must agree on library versions.
- `tests/test_sandbox.py`: a new test runs both tasks' visible tests inside the
  container, which proves ProgPy (and matplotlib, which it imports) works with a
  read-only root, HOME on /tmp and no network. CI builds the real image and runs it.
- No harness code changed. Both tasks use what PR 6 and Stage 5 already provide:
  hidden tests, `record_metric`, tags.

## 5. Checks done

- Each task fails on the starting repo and passes with `solution/` overlaid
  (`tests/test_harness.py` does this for every task).
- Full test suite: all pass, apart from one sandbox git test in my cloud session,
  where I had to build the image without apt (no git in it). CI builds the real
  image.
- `miniagent eval --dry-run --tags progpy` runs both through the runner, grader and
  store.
- **Not done:** a real model run. This session has no API key. Expected cost per
  Haiku run is $0.10 to $0.40 (40 to 50 steps); one run of each is the cheapest
  useful first signal:

  ```bash
  uv run --env-file .env miniagent eval --tags progpy --repeats 1 --model claude-haiku-5-5 --label progpy-first --max-total-cost 1
  uv run miniagent report --failures
  ```

## 6. Things to try

- Run both with Haiku and a stronger model. My guess: the EMA task is mostly about
  reading the spec carefully (Haiku may slip on one unit), the battery task about
  the modelling insight.
- Look at the traces: does the agent open ProgPy's source, or guess the API? How
  many steps does it spend on that?
- Make task 2 harder: delete `docs/battery-ageing.md` and see whether an agent
  finds a working parameterisation itself. Or add process noise and require a
  prediction interval, graded by coverage.
- Use the new tasks in the A/B experiment: they are long enough (40 to 50 steps)
  for context management settings to matter.

## 7. Follow-up: a harder battery task (`progpy-uav-battery-fleet-eod`)

After the first runs, Haiku passed `progpy-uav-battery-eod` 4/4 with a lower
error than my reference, so it stopped telling models apart. The hard variant
keeps the physics and changes the information problem.

**What changes.** Live snapshots end 60 to 180 s after power-on (preflight,
takeoff, a little cruise), which is when operators decide whether to fly the
full mission. Each pack has two earlier flights in a fleet database
(`data/packs/<pack>/`, loaded with `batt.data.load_pack_history`), each flown to
end of discharge. Packs age slightly between flights (capacity -0.4 %,
resistance +1 % per flight).

**Why that is harder.** Two minutes of voltage can't separate "worn pack" from
"high resistance" from "not fully charged": the easy task's fit gets 0/12 hidden
flights within 60 s. The agent has to notice that the history is where the
ageing information is, fit ageing on full discharges, carry it forward, and fit
only the launch charge on the live snapshot. That is the reference (12/12). The
prompt doesn't say this. The README only lists the fleet database among the data.

**Grading: count within 60 s, not the mean.** With a low launch charge, a climb
phase can pull the voltage under 3.0 V briefly, long before the pack is empty, so
the true end of discharge jumps by ~500 s across a 1 % change in charge. One such
flight would dominate a mean. The bar is 10 of 12 within 60 s.

**Speed.** ProgPy's `simulate_to` builds containers every step, and fitting a
2000 s history flight took 20 to 70 s. The reference copies BatteryCircuit's
voltage equations into a plain-float loop (identical to 1e-15, ~30x faster) and
caches each pack's ageing. Two of Haiku's easy-task runs had found the same trick.
