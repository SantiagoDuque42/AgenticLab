"""Generate the flight data for progpy-uav-battery-eod. Not part of the task repo:
the agent never sees how packs were aged or which seeds were used.

    uv run python tasks/progpy-uav-battery-eod/tools/generate.py

Each flight: a pack with hidden capacity ratio q, resistance factor r and launch
state of charge soc0, flown on a random mission plan (piecewise-constant current)
with ProgPy's BatteryCircuit until end of discharge (v < 3.0 V). Telemetry is cut
at a random point in the first half of the flight, with sensor noise.
"""

import csv
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
from progpy.models import BatteryCircuit  # noqa: E402

TASK = Path(__file__).resolve().parents[1]
CAPACITY_SCALED = ["qMax", "CMax", "Cbp0", "Cbp1", "Cbp2", "Cbp3"]
RESISTANCE_SCALED = ["Rs", "Rcp0"]


def aged_pack(q: float, r: float, soc0: float) -> BatteryCircuit:
    model = BatteryCircuit()
    p = model.parameters
    for name in CAPACITY_SCALED:
        p[name] *= q
    for name in RESISTANCE_SCALED:
        p[name] *= r
    p["x0"] = {"tb": p["Ta"], "qb": p["qMax"] - (1 - soc0) * p["CMax"], "qcp": 0.0, "qcs": 0.0}
    return model


def mission_plan(rng) -> list[dict]:
    plan = [
        {"phase": "preflight", "duration_s": 30, "current_a": 0.2},
        {"phase": "takeoff", "duration_s": 60, "current_a": round(rng.uniform(3.5, 4.5), 2)},
    ]
    t = 90
    while t < 9000:
        if rng.random() < 0.7:
            phase, amps = "cruise", rng.uniform(1.8, 3.0)
        else:
            phase, amps = "loiter-climb", rng.uniform(3.0, 4.0)
        duration = int(rng.uniform(120, 600))
        plan.append({"phase": phase, "duration_s": duration, "current_a": round(amps, 2)})
        t += duration
    return plan


def plan_current(plan: list[dict]):
    ends = np.cumsum([s["duration_s"] for s in plan])
    amps = [s["current_a"] for s in plan]

    def current(t: float) -> float:
        return amps[min(int(np.searchsorted(ends, t, side="right")), len(amps) - 1)]

    return current


def fly(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    q, r, soc0 = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.6), rng.uniform(0.85, 1.0)
    plan = mission_plan(rng)
    current = plan_current(plan)
    model = aged_pack(q, r, soc0)
    sim = model.simulate_to_threshold(
        lambda t, x=None: model.InputContainer({"i": current(t)}), dt=1.0, save_freq=1.0
    )
    eod = float(sim.times[-1])
    cut = min(int(rng.uniform(300, 900)), int(eod / 2))
    times = np.array(sim.times)[: cut + 1]
    volts = np.array([z["v"] for z in sim.outputs])[: cut + 1]
    temps = np.array([z["t"] for z in sim.outputs])[: cut + 1]
    amps = np.array([current(t) for t in times])
    telemetry = {
        "time_s": times,
        "current_a": amps + rng.normal(0, 0.03, amps.shape),
        "voltage_v": volts + rng.normal(0, 0.01, volts.shape),
        "temperature_k": temps + rng.normal(0, 0.1, temps.shape),
    }
    return {"plan": plan, "telemetry": telemetry, "eod_s": eod, "pack": (q, r, soc0)}


def write_flight(dest: Path, flight: dict) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "plan.json").write_text(json.dumps(flight["plan"], indent=1) + "\n")
    tel = flight["telemetry"]
    with open(dest / "telemetry.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(tel))
        for row in zip(*tel.values(), strict=True):
            writer.writerow([f"{row[0]:.0f}", f"{row[1]:.3f}", f"{row[2]:.4f}", f"{row[3]:.2f}"])


def write_set(root: Path, prefix: str, seeds, labels_file: Path) -> None:
    labels = {}
    for n, seed in enumerate(seeds, start=1):
        flight = fly(seed)
        fid = f"{prefix}{n:03d}"
        write_flight(root / fid, flight)
        labels[fid] = round(flight["eod_s"], 1)
        print(fid, labels[fid], len(flight["telemetry"]["time_s"]), np.round(flight["pack"], 3))
    labels_file.write_text(json.dumps(labels, indent=1) + "\n")


if __name__ == "__main__":
    # Visible: flights that have since landed, with their logged end of discharge.
    write_set(TASK / "repo/data/flights", "V", range(1000, 1012), TASK / "repo/data/landed.json")
    # Hidden: live flights, graded against the simulated truth.
    write_set(TASK / "hidden_tests/flights", "H", range(5000, 5012), TASK / "hidden_tests/truth.json")
