"""Experiment-orchestration convenience wrappers around the Rust core.

Thin Python layer over ``riven_rust``: converts native result objects into
plain dataclasses/dicts that are easy to plot, serialize, or feed into a
notebook, without exposing PyO3 class internals to the rest of the app.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import history as history_module
from . import riven_rust


@dataclass(frozen=True)
class ThresholdPoint:
    physical_error_rate: float
    trials: int
    logical_failures: int
    logical_error_rate: float
    analytic_logical_error_rate: float


def run_repetition_code_sweep(
    physical_error_rates: list[float],
    trials_per_point: int = 20_000,
    seed: int = 0,
) -> list[ThresholdPoint]:
    """Runs a Monte Carlo threshold sweep for the 3-qubit bit-flip code.

    For each physical error rate, simulates `trials_per_point` independent
    encode -> noise -> syndrome-extraction -> majority-vote-decode ->
    correct -> readout trials and records the empirical logical failure
    rate alongside the closed-form analytic rate (3p^2(1-p) + p^3), which
    exists for this code and is the standard sanity check that the
    simulation pipeline is correct.
    """
    points = riven_rust.run_bit_flip_threshold_sweep(physical_error_rates, trials_per_point, seed)
    return [
        ThresholdPoint(
            physical_error_rate=p.physical_error_rate,
            trials=p.trials,
            logical_failures=p.logical_failures,
            logical_error_rate=p.logical_error_rate,
            analytic_logical_error_rate=p.analytic_logical_error_rate,
        )
        for p in points
    ]


@dataclass(frozen=True)
class GenericThresholdPoint:
    code: str
    physical_error_rate: float
    trials: int
    logical_failures: int
    logical_error_rate: float
    analytic_logical_error_rate: float | None


def _from_native_generic(p) -> GenericThresholdPoint:
    return GenericThresholdPoint(
        code=p.code,
        physical_error_rate=p.physical_error_rate,
        trials=p.trials,
        logical_failures=p.logical_failures,
        logical_error_rate=p.logical_error_rate,
        analytic_logical_error_rate=p.analytic_logical_error_rate,
    )


CODE_CHOICES = ("bit_flip", "phase_flip", "shor9", "steane7", "surface")
DECODER_CHOICES = ("mwpm", "union_find", "belief_propagation")


def run_code_sweep(
    code: str,
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    distance: int = 3,
    decoder: str = "union_find",
) -> list[GenericThresholdPoint]:
    """Runs a Monte Carlo sweep for any code in `CODE_CHOICES`.

    `distance` and `decoder` apply when `code="surface"`. `decoder` is one of
    `DECODER_CHOICES`: `mwpm` (exact, capped at 24 matching nodes), `union_find`
    (scalable cluster growth), or `belief_propagation` (sum-product over the
    check matrix, falling back to `union_find` on non-convergence).
    """
    points = riven_rust.run_code_sweep(code, physical_error_rates, trials_per_point, seed, distance, decoder)
    return [_from_native_generic(p) for p in points]


def run_code_sweep_with_noise(
    code: str,
    physical_error_rates: list[float],
    device,
    noise,
    trials_per_point: int = 5_000,
    seed: int = 0,
    distance: int = 3,
    decoder: str = "union_find",
) -> list[GenericThresholdPoint]:
    """Hardware/noise-aware generalization of `run_code_sweep`: every trial
    runs through `device` (a `riven_rust.DeviceProfile`, e.g. from
    `riven.hardware.build_profile`) and `noise` (a `riven_rust.NoiseConfig`,
    e.g. from `riven.hardware.build_noise_config`) instead of the neutral,
    noiseless default. `device` must have at least as many qubits as the
    code being swept needs.
    """
    points = riven_rust.run_code_sweep_with_noise(
        code, physical_error_rates, trials_per_point, seed, device, noise, distance, decoder
    )
    return [_from_native_generic(p) for p in points]


@dataclass
class ExperimentConfig:
    code: str
    physical_error_rates: list[float]
    trials_per_point: int = 5_000
    seed: int = 0
    distance: int = 3
    decoder: str = "union_find"
    device: Any | None = None
    noise: Any | None = None


def run_batch(
    configs: list[ExperimentConfig],
    history: history_module.ExperimentHistory | None = None,
    persist: bool = True,
) -> list[GenericThresholdPoint]:
    """Runs a batch of heterogeneous `ExperimentConfig` entries and optionally
    persists every resulting point to `riven.history.ExperimentHistory`.
    """
    all_points: list[GenericThresholdPoint] = []
    for config in configs:
        if (config.device is None) != (config.noise is None):
            raise ValueError("ExperimentConfig must specify both 'device' and 'noise', or neither")
        if config.device is not None and config.noise is not None:
            points = run_code_sweep_with_noise(
                config.code,
                config.physical_error_rates,
                config.device,
                config.noise,
                config.trials_per_point,
                config.seed,
                config.distance,
                config.decoder,
            )
        else:
            points = run_code_sweep(
                config.code,
                config.physical_error_rates,
                config.trials_per_point,
                config.seed,
                config.distance,
                config.decoder,
            )
        all_points.extend(points)

    if persist and all_points:
        target = history if history is not None else history_module.default_history()
        target.record_points(all_points)

    return all_points


@dataclass(frozen=True)
class CircuitDiagram:
    code: str
    num_qubits: int
    instructions: list[tuple[str, list[int]]]


def circuit_diagram(code: str, distance: int = 3, decoder: str = "union_find") -> CircuitDiagram:
    """Returns a deterministic representative circuit for `code` (prep, encode,
    all-zero-syndrome correction, and readout) for diagram rendering.
    """
    num_qubits, instructions = riven_rust.circuit_diagram(code, distance, decoder)
    return CircuitDiagram(code=code, num_qubits=num_qubits, instructions=instructions)


def run_surface_distance_sweep(
    distances: list[int],
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    decoder: str = "union_find",
) -> list[GenericThresholdPoint]:
    """Sweeps physical error rate across multiple surface-code distances."""
    points = riven_rust.run_surface_distance_sweep(distances, physical_error_rates, trials_per_point, seed, decoder)
    return [_from_native_generic(p) for p in points]


def run_surface_multiround_sweep(
    distance: int,
    rounds: int,
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    decoder: str = "union_find",
) -> list[GenericThresholdPoint]:
    """Sweeps physical error rate for a multi-round surface-code trial."""
    points = riven_rust.run_surface_multiround_sweep(
        distance, rounds, physical_error_rates, trials_per_point, seed, decoder
    )
    return [_from_native_generic(p) for p in points]
