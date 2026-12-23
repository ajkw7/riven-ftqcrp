"""Benchmarking suite for comparing codes, decoders, and hardware presets on
runtime, Python-side allocation, logical error rate, and coarse threshold
crossing.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares

from . import experiments


@dataclass(frozen=True)
class ThresholdEstimate:
    """Result of finite-size-scaling threshold estimation."""

    threshold: float | None
    nu: float | None
    threshold_stderr: float | None
    residual_rms: float | None
    method: str


@dataclass
class BenchmarkResult:
    label: str
    runtime_seconds: float
    peak_memory_bytes: int
    logical_error_rate: float | None = None
    trials: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    logical_failures: int | None = None
    #: See `GenericThresholdPoint.union_find_trials`.
    union_find_trials: int | None = None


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
        logical_failures=point.logical_failures,
        union_find_trials=point.union_find_trials,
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


def _crossing_guess(by_p: dict[float, dict[int, float]], smallest_d: int, largest_d: int) -> float | None:
    """Error rate where the larger distance goes from better to worse, or None.

    Equal rates alone are no crossing: at low error rates both are often zero.
    """
    ps = sorted(by_p)
    prev_p: float | None = None
    prev_diff: float | None = None
    equal: list[float] = []  # rates with no difference since the last negative one
    for p in ps:
        rates = by_p[p]
        if smallest_d not in rates or largest_d not in rates:
            continue
        diff = rates[largest_d] - rates[smallest_d]
        if diff == 0.0:
            equal.append(p)
            continue
        if prev_diff is not None and prev_p is not None and prev_diff < 0.0 < diff:
            if equal:
                return sum(equal) / len(equal)
            t = -prev_diff / (diff - prev_diff)
            return prev_p + t * (p - prev_p)
        prev_p, prev_diff = p, diff
        equal = []
    return None


def fit_threshold_fss(points: list[experiments.GenericThresholdPoint]) -> ThresholdEstimate:
    """Estimates the surface-code threshold by finite-size-scaling collapse.

    Fits `p_L(p, d) = A + B * x + C * x^2` with `x = (p - p_th) * d^(1/nu)`
    using weighted nonlinear least squares over binomial standard errors.
    Falls back to linear crossing interpolation when fewer than 5 points are
    available, or returns `method="none"` when no crossing is observed.
    """
    by_p: dict[float, dict[int, float]] = {}
    d_arr: list[float] = []
    p_arr: list[float] = []
    y_arr: list[float] = []
    n_arr: list[float] = []
    for pt in points:
        d = int(pt.code.split("_d")[1].split("_")[0])
        by_p.setdefault(pt.physical_error_rate, {})[d] = pt.logical_error_rate
        d_arr.append(float(d))
        p_arr.append(float(pt.physical_error_rate))
        y_arr.append(float(pt.logical_error_rate))
        n_arr.append(float(max(pt.trials, 1)))

    distances = sorted({int(d) for d in d_arr})
    if len(distances) < 2:
        raise ValueError("estimate_threshold needs at least 2 distinct distances to find a crossing")

    p_crossing = _crossing_guess(by_p, distances[0], distances[-1])
    if p_crossing is None:
        return ThresholdEstimate(None, None, None, None, "none")
    if len(points) < 5:
        return ThresholdEstimate(p_crossing, None, None, None, "crossing_interpolation")

    d_vec = np.asarray(d_arr, dtype=np.float64)
    p_vec = np.asarray(p_arr, dtype=np.float64)
    y_vec = np.asarray(y_arr, dtype=np.float64)
    n_vec = np.asarray(n_arr, dtype=np.float64)
    sigma = np.sqrt(np.maximum(y_vec * (1.0 - y_vec), 0.25 / n_vec) / n_vec)

    p_min, p_max = float(np.min(p_vec)), float(np.max(p_vec))
    p_mid = 0.5 * (p_min + p_max)
    lower = np.array([p_min, 0.1, 0.0, -1e4, -1e4], dtype=np.float64)
    upper = np.array([p_max, 4.0, 1.0, 1e4, 1e4], dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        p_th, inv_nu, a, b, c = params
        x = (p_vec - p_th) * np.power(d_vec, inv_nu)
        pred = a + b * x + c * x * x
        return (pred - y_vec) / sigma

    a0 = float(np.clip(np.mean(y_vec), 0.01, 0.99))
    best_res = None
    for p0 in (p_crossing, p_mid):
        x0 = np.array([np.clip(p0, p_min, p_max), 0.7, a0, 1.0, 0.0], dtype=np.float64)
        res = least_squares(residuals, x0, bounds=(lower, upper), max_nfev=2_000)
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    p_th, inv_nu, _a, _b, _c = best_res.x
    dof = max(len(y_vec) - 5, 1)
    s2 = float(np.sum(best_res.fun**2)) / dof
    rms = math.sqrt(float(np.mean(best_res.fun**2)))
    cov = np.linalg.pinv(best_res.jac.T @ best_res.jac) * s2
    stderr = math.sqrt(max(float(cov[0, 0]), 0.0)) if cov.shape == (5, 5) else None
    return ThresholdEstimate(
        threshold=float(p_th),
        nu=float(1.0 / inv_nu),
        threshold_stderr=stderr if stderr is not None and math.isfinite(stderr) else None,
        residual_rms=rms if math.isfinite(rms) else None,
        method="finite_size_scaling",
    )


def estimate_threshold_detailed(
    distances: list[int],
    physical_error_rates: list[float],
    trials_per_point: int = 3_000,
    seed: int = 0,
    decoder: str = "union_find",
) -> ThresholdEstimate:
    """Runs a distance sweep and estimates threshold via finite-size-scaling."""
    if len(set(distances)) < 2:
        raise ValueError("estimate_threshold needs at least 2 distinct distances to find a crossing")
    points = experiments.run_surface_distance_sweep(
        distances, physical_error_rates, trials_per_point, seed, decoder
    )
    return fit_threshold_fss(points)


def estimate_threshold(
    distances: list[int],
    physical_error_rates: list[float],
    trials_per_point: int = 3_000,
    seed: int = 0,
    decoder: str = "union_find",
) -> float | None:
    """Surface-code threshold estimate via finite-size-scaling curve fitting."""
    return estimate_threshold_detailed(
        distances, physical_error_rates, trials_per_point, seed, decoder
    ).threshold
