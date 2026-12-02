"""Flight records: the live telemetry downlinked so far and the mission plan."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Flight:
    flight_id: str
    pack_id: str | None  # battery pack flown; None for history records loaded on their own
    plan: list[dict]  # phases in order: {"phase", "duration_s", "current_a"}
    telemetry: dict[str, np.ndarray]  # time_s, current_a, voltage_v, temperature_k at 1 Hz

    @property
    def now_s(self) -> float:
        """Time of the latest telemetry sample, seconds since power-on."""
        return float(self.telemetry["time_s"][-1])

    def planned_current(self, t: float) -> float:
        """Current draw the mission plan calls for at time t (A). After the last
        phase the plan holds its final current."""
        end = 0.0
        for phase in self.plan:
            end += phase["duration_s"]
            if t < end:
                return phase["current_a"]
        return self.plan[-1]["current_a"]


def load_flight(path: Path, pack_id: str | None = None) -> Flight:
    plan = json.loads((path / "plan.json").read_text())
    with open(path / "telemetry.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    telemetry = {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}
    meta = path / "meta.json"
    if pack_id is None and meta.exists():
        pack_id = json.loads(meta.read_text())["pack_id"]
    return Flight(path.name, pack_id, plan, telemetry)


def load_flights(root: Path = DATA / "live") -> list[Flight]:
    """Live flights: telemetry received so far, plan, and which pack is flying."""
    return [load_flight(p) for p in sorted(root.iterdir()) if (p / "plan.json").exists()]


def load_pack_history(pack_id: str, root: Path = DATA / "packs") -> list[Flight]:
    """Earlier flights of a pack from the fleet database, oldest first. Each one was
    flown until end of discharge, so its telemetry ends at its EOD."""
    folder = root / pack_id
    if not folder.exists():
        return []
    return [load_flight(p, pack_id) for p in sorted(folder.iterdir()) if p.is_dir()]


def landed_eod(path: Path = DATA / "landed.json") -> dict[str, float]:
    """Logged end of discharge (s since power-on) of the flights that have landed."""
    return json.loads(path.read_text())
