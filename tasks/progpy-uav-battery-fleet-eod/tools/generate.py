"""Generate the data for progpy-uav-battery-fleet-eod (not part of the task repo).

    uv run python tasks/progpy-uav-battery-fleet-eod/tools/generate.py

Like progpy-uav-battery-eod, but the live telemetry stops 60 to 180 s after power-on,
too early to identify a pack's ageing from the flight alone. Every pack has 2 earlier
flights, flown to end of discharge, in the fleet database (data/packs/). Packs age a
little between flights (capacity -0.4 %, resistance +1 % per flight), so the history
is close but not exact.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "progpy-uav-battery-eod" / "tools"))
from generate import aged_pack, mission_plan, plan_current, write_flight  # noqa: E402

TASK = HERE.parent
Q_PER_FLIGHT, R_PER_FLIGHT = 0.004, 0.01


def simulate(q, r, soc0, plan, rng, cut=None):
    current = plan_current(plan)
    model = aged_pack(q, r, soc0)
    sim = model.simulate_to_threshold(
        lambda t, x=None: model.InputContainer({"i": current(t)}), dt=1.0, save_freq=1.0
    )
    eod = float(sim.times[-1])
    n = len(sim.times) if cut is None else cut + 1
    times = np.array(sim.times)[:n]
    volts = np.array([z["v"] for z in sim.outputs])[:n]
    temps = np.array([z["t"] for z in sim.outputs])[:n]
    amps = np.array([current(t) for t in times])
    telemetry = {
        "time_s": times,
        "current_a": amps + rng.normal(0, 0.03, amps.shape),
        "voltage_v": volts + rng.normal(0, 0.01, volts.shape),
        "temperature_k": temps + rng.normal(0, 0.1, temps.shape),
    }
    return {"plan": plan, "telemetry": telemetry, "eod_s": eod}


def make(live_root: Path, prefix: str, seeds, labels_file: Path) -> None:
    labels = {}
    for n, seed in enumerate(seeds, start=1):
        rng = np.random.default_rng(seed)
        q, r = rng.uniform(0.7, 1.0), rng.uniform(1.0, 1.6)
        pack = f"PK-{seed:04d}"
        for k in (2, 1):  # two earlier flights, older first
            hist = simulate(
                q + k * Q_PER_FLIGHT, r - k * R_PER_FLIGHT, rng.uniform(0.95, 1.0),
                mission_plan(rng), rng,
            )
            write_flight(TASK / "repo/data/packs" / pack / f"{pack}-past{3 - k}", hist)
        cut = int(rng.uniform(60, 180))
        live = simulate(q, r, rng.uniform(0.85, 1.0), mission_plan(rng), rng, cut=cut)
        fid = f"{prefix}{n:03d}"
        write_flight(live_root / fid, live)
        (live_root / fid / "meta.json").write_text(json.dumps({"pack_id": pack}) + "\n")
        labels[fid] = round(live["eod_s"], 1)
        print(fid, pack, labels[fid], cut, round(q, 3), round(r, 3))
    labels_file.write_text(json.dumps(labels, indent=1) + "\n")


if __name__ == "__main__":
    make(TASK / "repo/data/live", "V", range(2000, 2012), TASK / "repo/data/landed.json")
    make(TASK / "hidden_tests/live", "H", range(6000, 6012), TASK / "hidden_tests/truth.json")
