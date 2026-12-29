"""Experiment-orchestration convenience wrappers around the Rust core.

Thin Python layer over ``riven_rust``: converts native result objects into
plain dataclasses/dicts that are easy to plot, serialize, or feed into a
notebook, without exposing PyO3 class internals to the rest of the app.
"""

from __future__ import annotations

import hashlib
import inspect
import random
import warnings
from dataclasses import dataclass
from typing import Any, Sequence

from . import hardware as hardware_module
from . import history as history_module
from . import plugins as plugins_module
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
    #: Trials in which union-find did some of the decoding that
    #: ``decoder="belief_propagation"`` was asked for; None for other decoders.
    union_find_trials: int | None = None


def union_find_note(points: Sequence[GenericThresholdPoint]) -> str | None:
    """Says how often union-find ran instead of the requested belief propagation, if it did."""
    asked = [p for p in points if getattr(p, "union_find_trials", None) is not None]
    fallbacks = sum(p.union_find_trials for p in asked)
    if not fallbacks:
        return None
    return (
        f"union-find did some or all of the decoding in {fallbacks} of {sum(p.trials for p in asked)} "
        "belief_propagation trials (no convergence, or more than one round to decode)"
    )


def _from_native_generic(p) -> GenericThresholdPoint:
    return GenericThresholdPoint(
        code=p.code,
        physical_error_rate=p.physical_error_rate,
        trials=p.trials,
        logical_failures=p.logical_failures,
        logical_error_rate=p.logical_error_rate,
        analytic_logical_error_rate=p.analytic_logical_error_rate,
        union_find_trials=p.union_find_trials,
    )


CODE_CHOICES = ("bit_flip", "phase_flip", "shor9", "steane7", "surface")
DECODER_CHOICES = ("mwpm", "union_find", "belief_propagation")


def _merge_unique(built_in: tuple[str, ...], registered: list[str]) -> list[str]:
    out = list(built_in)
    for name in registered:
        if name not in out:
            out.append(name)
    return out


def available_codes() -> list[str]:
    """Built-in codes plus any codes registered via `riven.plugins`."""
    return _merge_unique(CODE_CHOICES, plugins_module.list_codes())


def available_decoders() -> list[str]:
    """Built-in decoders plus any decoders registered via `riven.plugins`."""
    return _merge_unique(DECODER_CHOICES, plugins_module.list_decoders())


def available_noise_models() -> list[str]:
    """Noise models registered via `riven.plugins`."""
    return plugins_module.list_noise_models()


def _normalize_plugin_points(code: str, raw_points: Any) -> list[GenericThresholdPoint]:
    out: list[GenericThresholdPoint] = []
    for item in raw_points:
        if isinstance(item, GenericThresholdPoint):
            out.append(item)
        elif isinstance(item, dict):
            trials = int(item["trials"])
            failures = int(item["logical_failures"])
            ler = float(item.get("logical_error_rate", failures / max(trials, 1)))
            out.append(
                GenericThresholdPoint(
                    code=str(item.get("code", code)),
                    physical_error_rate=float(item["physical_error_rate"]),
                    trials=trials,
                    logical_failures=failures,
                    logical_error_rate=ler,
                    analytic_logical_error_rate=item.get("analytic_logical_error_rate"),
                )
            )
        else:
            raise TypeError(
                f"code plugin '{code}' returned unsupported point type {type(item).__name__}"
            )
    return out


def _resolve_noise_plugin(noise: Any, device: Any) -> Any:
    if not isinstance(noise, str):
        return noise
    factory = plugins_module.get_noise_model(noise)
    sig = inspect.signature(factory)
    produced = factory(device) if len(sig.parameters) >= 1 else factory()
    if isinstance(produced, dict):
        return hardware_module.build_noise_config(**produced)
    return produced


def _invoke_plugin_decoder(decoder_fn, defects: list[int], context: dict[str, Any]) -> list[int]:
    sig = inspect.signature(decoder_fn)
    params = list(sig.parameters.values())
    accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if accepts_varargs or len(params) >= 2:
        raw = decoder_fn(defects, context)
    else:
        raw = decoder_fn(defects)
    return [int(q) for q in raw]


def _measure_surface_syndrome(
    tableau: Any,
    checks: list[tuple[str, int, list[int], int, int]],
    kind: str,
) -> list[int]:
    fired: list[int] = []
    for c_kind, ancilla, data_qubits, _row, _col in checks:
        if c_kind != kind:
            continue
        if tableau.measure(ancilla) == 1:
            tableau.x(ancilla)
        if kind == "Z":
            for q in data_qubits:
                tableau.cnot(q, ancilla)
            outcome = tableau.measure(ancilla)
        else:
            tableau.h(ancilla)
            for q in data_qubits:
                tableau.cnot(ancilla, q)
            tableau.h(ancilla)
            outcome = tableau.measure(ancilla)
        if outcome == 1:
            fired.append(ancilla)
    fired.sort()
    return fired


def _run_surface_trial_with_plugin_decoder(
    lattice: Any,
    p: float,
    seed: int,
    decoder_fn,
    rounds: int = 1,
) -> dict[str, Any]:
    rng = random.Random(seed)
    num_data = int(lattice.num_data)
    num_ancilla = int(lattice.num_ancilla)
    checks = list(lattice.checks())
    check_to_data = {anc: list(data) for _k, anc, data, _r, _c in checks}
    tableau = riven_rust.StabilizerTableau(num_data + num_ancilla, seed)

    # Collapse into stabilizer ground state. The X checks have random outcomes,
    # and an error shows as a change from them.
    x_reference = _measure_surface_syndrome(tableau, checks, "X")
    _measure_surface_syndrome(tableau, checks, "Z")

    logical_bit_in = bool(rng.getrandbits(1))
    if logical_bit_in:
        for q in lattice.logical_x:
            tableau.x(q)

    x_history: list[list[int]] = []
    z_history: list[list[int]] = []
    x_defects: list[int] = []
    z_defects: list[int] = []
    for r in range(rounds):
        for q in range(num_data):
            if rng.random() < p:
                tableau.x(q)
            if rng.random() < p:
                tableau.z(q)
        x_defects = sorted(set(x_reference).symmetric_difference(_measure_surface_syndrome(tableau, checks, "X")))
        z_defects = _measure_surface_syndrome(tableau, checks, "Z")
        x_history.append(x_defects)
        z_history.append(z_defects)

        ctx_x = {
            "kind": "X",
            "distance": lattice.distance,
            "num_data": num_data,
            "checks": checks,
            "check_to_data": check_to_data,
            "p": p,
            "round": r,
        }
        ctx_z = dict(ctx_x, kind="Z")
        if r == rounds - 1:
            for q in _invoke_plugin_decoder(decoder_fn, x_defects, ctx_x):
                if 0 <= q < num_data:
                    tableau.z(q)
            for q in _invoke_plugin_decoder(decoder_fn, z_defects, ctx_z):
                if 0 <= q < num_data:
                    tableau.x(q)

    parity = 0
    for q in lattice.logical_z:
        parity ^= tableau.measure(q)
    logical_bit_out = bool(parity & 1)
    return {
        "rounds": rounds,
        "logical_bit_in": int(logical_bit_in),
        "logical_bit_out": int(logical_bit_out),
        "logical_error": logical_bit_in != logical_bit_out,
        "num_x_defects": len(x_defects),
        "num_z_defects": len(z_defects),
        "num_measurement_blips": None if rounds == 1 else 0,
        "x_defect_history": x_history,
        "z_defect_history": z_history,
        "x_matched_pairs": [],
        "z_matched_pairs": [],
    }


def _trial_seed(seed: int, point: int, trial: int) -> int:
    """64-bit seed for one trial. Sums such as ``seed + trial`` would give
    neighbouring seeds almost the same trials."""
    digest = hashlib.blake2b(f"{seed}/{point}/{trial}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _run_surface_sweep_with_plugin_decoder(
    physical_error_rates: list[float],
    trials_per_point: int,
    seed: int,
    distance: int,
    decoder_name: str,
) -> list[GenericThresholdPoint]:
    decoder_fn = plugins_module.get_decoder(decoder_name)
    lattice = riven_rust.SurfaceCodeLattice(distance)
    label = f"surface_d{distance}_{decoder_name}"
    points: list[GenericThresholdPoint] = []
    for p_idx, p in enumerate(physical_error_rates):
        failures = 0
        for t_idx in range(trials_per_point):
            trial_seed = _trial_seed(seed, p_idx, t_idx)
            result = _run_surface_trial_with_plugin_decoder(lattice, p, trial_seed, decoder_fn)
            if result["logical_error"]:
                failures += 1
        points.append(
            GenericThresholdPoint(
                code=label,
                physical_error_rate=float(p),
                trials=trials_per_point,
                logical_failures=failures,
                logical_error_rate=failures / trials_per_point,
                analytic_logical_error_rate=None,
            )
        )
    return points


def run_code_sweep(
    code: str,
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    distance: int = 3,
    decoder: str = "union_find",
) -> list[GenericThresholdPoint]:
    """Runs a Monte Carlo sweep for any built-in or plugin-registered code/decoder.

    `distance` and `decoder` apply when `code="surface"`. `decoder` is one of
    `DECODER_CHOICES` or a name registered via `riven.plugins.register_decoder`.
    `belief_propagation` falls back to union-find where it does not converge;
    each point's `union_find_trials` counts the trials in which it did.
    """
    if code not in CODE_CHOICES and code in plugins_module.list_codes():
        plugin_fn = plugins_module.get_code(code)
        raw = plugin_fn(physical_error_rates, trials_per_point, seed, distance=distance, decoder=decoder)
        return _normalize_plugin_points(code, raw)
    if code == "surface" and decoder not in DECODER_CHOICES and decoder in plugins_module.list_decoders():
        return _run_surface_sweep_with_plugin_decoder(
            physical_error_rates, trials_per_point, seed, distance, decoder
        )
    points = riven_rust.run_code_sweep(code, physical_error_rates, trials_per_point, seed, distance, decoder)
    return [_from_native_generic(p) for p in points]


# These channels only cause Z errors. The bit-flip, surface and Steane trials store
# a Z-basis logical bit, which Z errors on the data leave alone.
_Z_ONLY_NOISE = (
    "coherent_over_rotation_rad",
    "crosstalk_strength_rad",
    "cosmic_ray_rate_per_shot",
    "correlated_error_groups",
)
BASIS_CHOICES = ("z", "x")
#: Codes that `run_code_sweep_with_noise` can also run with ``basis="x"``.
X_BASIS_CODES = ("bit_flip", "steane7", "surface")


def hidden_noise_warning(code: str, noise: Any, basis: str = "z") -> str | None:
    """Says which enabled noise channels cannot affect a sweep's result, if any."""
    if basis != "z" or code not in X_BASIS_CODES:
        return None
    hidden = [name for name in _Z_ONLY_NOISE if getattr(noise, name)]
    if not hidden:
        return None
    return (
        f"{', '.join(hidden)} only cause Z errors, which do not affect the logical error rate "
        f"of Z-basis '{code}' trials; to see them, use basis='x'"
    )


def run_code_sweep_with_noise(
    code: str,
    physical_error_rates: list[float],
    device,
    noise,
    trials_per_point: int = 5_000,
    seed: int = 0,
    distance: int = 3,
    decoder: str = "union_find",
    basis: str = "z",
) -> list[GenericThresholdPoint]:
    """Hardware/noise-aware generalization of `run_code_sweep`.

    `noise` may be a `riven_rust.NoiseConfig` or the name of a noise-model
    plugin registered via `riven.plugins.register_noise_model`.

    `basis` is the basis the logical bit is stored in. Coherent, crosstalk,
    cosmic-ray and correlated-group noise only cause Z errors, which `"z"`
    trials of the codes in `X_BASIS_CODES` cannot show (a warning says so if they
    are on). `"x"` trials of those codes show them.
    The bit-flip code does not correct Z errors, so there they always count.

    Decoder plugins run in a simulation without hardware noise, so combining
    one with enabled noise raises `ValueError`.
    """
    resolved_noise = _resolve_noise_plugin(noise, device)
    if code not in CODE_CHOICES and code in plugins_module.list_codes():
        if basis != "z":
            raise ValueError(f"basis applies only to built-in codes, not to the plugin '{code}'")
        plugin_fn = plugins_module.get_code(code)
        raw = plugin_fn(
            physical_error_rates,
            trials_per_point,
            seed,
            distance=distance,
            decoder=decoder,
            device=device,
            noise=resolved_noise,
        )
        return _normalize_plugin_points(code, raw)
    if code == "surface" and decoder not in DECODER_CHOICES and decoder in plugins_module.list_decoders():
        if not resolved_noise.is_noop() or basis != "z":
            raise ValueError(
                f"decoder plugin '{decoder}' cannot be combined with hardware noise or basis='x'; "
                f"use a built-in decoder {DECODER_CHOICES}, or run_code_sweep for a sweep without hardware noise"
            )
        return _run_surface_sweep_with_plugin_decoder(
            physical_error_rates, trials_per_point, seed, distance, decoder
        )
    points = riven_rust.run_code_sweep_with_noise(
        code, physical_error_rates, trials_per_point, seed, device, resolved_noise, distance, decoder, basis
    )
    hidden = hidden_noise_warning(code, resolved_noise, basis)
    if hidden:
        warnings.warn(hidden, stacklevel=2)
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
    basis: str = "z"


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
        if config.noise is None and config.basis != "z":
            raise ValueError("ExperimentConfig 'basis' needs 'device' and 'noise'")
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
                config.basis,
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
    if code not in CODE_CHOICES and code in plugins_module.list_codes():
        plugin_fn = plugins_module.get_code(code)
        diagram_fn = getattr(plugin_fn, "circuit_diagram", None)
        if callable(diagram_fn):
            num_qubits, instructions = diagram_fn(distance=distance, decoder=decoder)
            return CircuitDiagram(code=code, num_qubits=num_qubits, instructions=instructions)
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
    """Sweeps physical error rate for a multi-round surface-code trial.

    Belief propagation cannot decode several rounds, so `belief_propagation`
    runs union-find here, and the points' `code` says so.
    """
    points = riven_rust.run_surface_multiround_sweep(
        distance, rounds, physical_error_rates, trials_per_point, seed, decoder
    )
    return [_from_native_generic(p) for p in points]


def run_surface_multiround_sweep_with_noise(
    distance: int,
    rounds: int,
    physical_error_rates: list[float],
    device,
    noise,
    trials_per_point: int = 5_000,
    seed: int = 0,
    decoder: str = "union_find",
    basis: str = "z",
) -> list[GenericThresholdPoint]:
    """`run_surface_multiround_sweep` with hardware noise.

    `device`, `noise` and `basis` are as in `run_code_sweep_with_noise`; the
    device needs `2 * distance**2 - 1` qubits.
    """
    resolved_noise = _resolve_noise_plugin(noise, device)
    points = riven_rust.run_surface_multiround_sweep_with_noise(
        distance, rounds, physical_error_rates, trials_per_point, seed, device, resolved_noise, decoder, basis
    )
    hidden = hidden_noise_warning("surface", resolved_noise, basis)
    if hidden:
        warnings.warn(hidden, stacklevel=2)
    return [_from_native_generic(p) for p in points]
