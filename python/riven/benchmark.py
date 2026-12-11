"""Benchmarking suite for comparing codes, decoders, and hardware presets on
runtime, Python-side allocation, logical error rate, and coarse threshold
crossing.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable

from . import experiments


@dataclass
class BenchmarkResult:
    label: str
    runtime_seconds: float
    peak_memory_bytes: int
    logical_error_rate: float | None = None
    trials: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _time_and_memory(fn: Callable[[], Any]) -> tuple[Any, float, int]:
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return result, elapsed, peak


def benchmark_code(
    code: str,
    p: float,
    trials: int = 2_000,
    seed: int = 0,
    distance: int = 3,
    decoder: str = "union_find",
) -> BenchmarkResult:
    """Runtime, peak Python-side allocation, and logical error rate for one
    code/decoder/distance/p combination."""
    label = code + (f"_d{distance}_{decoder}" if code == "surface" else "")

    def run():
        return experiments.run_code_sweep(code, [p], trials, seed, distance, decoder)

    points, elapsed, peak = _time_and_memory(run)
    point = points[0]
    return BenchmarkResult(
        label=label,
        runtime_seconds=elapsed,
        peak_memory_bytes=peak,
        logical_error_rate=point.logical_error_rate,
        trials=trials,
        extra={"physical_error_rate": p, "distance": distance, "decoder": decoder},
    )


def compare_codes(
    codes: list[str],
    p: float,
    trials: int = 2_000,
    seed: int = 0,
    distance: int = 3,
    decoder: str = "union_find",
) -> list[BenchmarkResult]:
    return [benchmark_code(c, p, trials, seed, distance, decoder) for c in codes]


def compare_decoders(distances: list[int], p: float, trials: int = 2_000, seed: int = 0) -> list[BenchmarkResult]:
    return [
        benchmark_code("surface", p, trials, seed, d, decoder)
        for d in distances
        for decoder in experiments.DECODER_CHOICES
    ]


def compare_hardware(presets: list[str], size: int = 4) -> list[dict[str, Any]]:
    """Static calibration comparison across hardware presets."""
    from . import hardware

    rows = []
    for preset in presets:
        profile = hardware.build_profile(preset, size)
        summary = hardware.summarize(profile)
        max_gate_ns = max(summary.gate_durations_ns.values(), default=1.0) or 1.0
        rows.append(
            {
                "preset": preset,
                "t1_us": summary.t1_us,
                "t2_us": summary.t2_us,
                "avg_gate_fidelity": sum(summary.gate_fidelities.values()) / max(len(summary.gate_fidelities), 1),
                "coherence_to_gate_ratio_heuristic": (summary.t2_us * 1000.0) / max_gate_ns,
                "connectivity_degree_heuristic": (2 * len(summary.connectivity)) / max(summary.num_qubits, 1),
            }
        )
    return rows


def estimate_threshold(
    distances: list[int],
    physical_error_rates: list[float],
    trials_per_point: int = 3_000,
    seed: int = 0,
    decoder: str = "union_find",
) -> float | None:
    """Coarse surface-code threshold estimate: the smallest swept physical
    error rate at which the largest distance stops beating the smallest.
    Uses a simple crossing heuristic rather than finite-size-scaling fitting.
    """
    if len(set(distances)) < 2:
        raise ValueError("estimate_threshold needs at least 2 distinct distances to find a crossing")
    points = experiments.run_surface_distance_sweep(distances, physical_error_rates, trials_per_point, seed, decoder)
    by_p: dict[float, dict[int, float]] = {}
    for pt in points:
        d = int(pt.code.split("_d")[1].split("_")[0])
        by_p.setdefault(pt.physical_error_rate, {})[d] = pt.logical_error_rate

    smallest_d, largest_d = min(distances), max(distances)
    for p in sorted(by_p):
        rates = by_p[p]
        if rates[largest_d] >= rates[smallest_d]:
            return p
    return None
