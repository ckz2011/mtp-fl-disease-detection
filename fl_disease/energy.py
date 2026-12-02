"""Measure latency and (where possible) energy of model inference.

Energy sources, tried in order:
1. Intel/AMD RAPL counters via /sys/class/powercap (Linux, CPU package energy;
   a hardware measurement, usually needs read permission on the counter files).
2. CodeCarbon, if installed (an estimate based on hardware power models).
If neither is available, only latency is reported.
"""
from __future__ import annotations

import glob
import time
from dataclasses import dataclass
from pathlib import Path

RAPL_GLOB = "/sys/class/powercap/intel-rapl:*/energy_uj"


@dataclass
class Measurement:
    runs: int
    total_seconds: float
    energy_joules: float | None
    source: str

    @property
    def latency_ms(self) -> float:
        return 1000 * self.total_seconds / self.runs

    @property
    def joules_per_run(self) -> float | None:
        return None if self.energy_joules is None else self.energy_joules / self.runs


class RaplMeter:
    """Reads cumulative package energy counters (microjoules), handling wrap-around."""

    def __init__(self):
        self.files = [Path(p) for p in sorted(glob.glob(RAPL_GLOB))
                      if ":" not in Path(p).parent.name.split("intel-rapl:")[1]]
        self.max_range = [int((f.parent / "max_energy_range_uj").read_text()) for f in self.files]

    @classmethod
    def available(cls) -> bool:
        try:
            meter = cls()
            meter._read()
            return bool(meter.files)
        except OSError:
            return False

    def _read(self) -> list[int]:
        return [int(f.read_text()) for f in self.files]

    def start(self):
        self._start = self._read()

    def stop(self) -> float:
        end = self._read()
        total = 0
        for s, e, rng in zip(self._start, end, self.max_range):
            total += e - s if e >= s else e + rng - s
        return total / 1e6


def measure(fn, runs: int = 50, warmup: int = 5) -> Measurement:
    """Call ``fn()`` ``runs`` times after ``warmup`` calls and measure the batch."""
    for _ in range(warmup):
        fn()

    if RaplMeter.available():
        meter = RaplMeter()
        meter.start()
        t0 = time.perf_counter()
        for _ in range(runs):
            fn()
        elapsed = time.perf_counter() - t0
        return Measurement(runs, elapsed, meter.stop(), "rapl")

    try:
        from codecarbon import OfflineEmissionsTracker
    except ImportError:
        OfflineEmissionsTracker = None

    if OfflineEmissionsTracker is not None:
        tracker = OfflineEmissionsTracker(country_iso_code="FIN", log_level="error", save_to_file=False)
        tracker.start()
        t0 = time.perf_counter()
        for _ in range(runs):
            fn()
        elapsed = time.perf_counter() - t0
        tracker.stop()
        kwh = tracker.final_emissions_data.energy_consumed
        return Measurement(runs, elapsed, kwh * 3.6e6, "codecarbon-estimate")

    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    return Measurement(runs, time.perf_counter() - t0, None, "latency-only")
