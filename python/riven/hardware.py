"""Hardware calibration profiles wrapping the Rust `DeviceProfile` presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import riven_rust

PRESET_BUILDERS = {
    "superconducting_transmon": riven_rust.superconducting_transmon,
    "trapped_ion": riven_rust.trapped_ion,
    "neutral_atom": riven_rust.neutral_atom,
    "spin_qubit": riven_rust.spin_qubit,
    "photonic": riven_rust.photonic_device,
}


@dataclass(frozen=True)
class DeviceSummary:
    """A serializable snapshot of a `DeviceProfile`, for benchmarking,
    reports, and the UI's hardware-profile panel."""

    name: str
    num_qubits: int
    t1_us: float
    t2_us: float
    frequency_ghz: float
    measurement_fidelity: float
    reset_fidelity: float
    temperature_mk: float
    native_gate_set: list[str]
    connectivity: list[tuple[int, int]]
    pulse_timing_jitter_ns: float
    readout_duration_ns: float
    gate_durations_ns: dict[str, float]
    gate_fidelities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_qubits": self.num_qubits,
            "t1_us": self.t1_us,
            "t2_us": self.t2_us,
            "frequency_ghz": self.frequency_ghz,
            "measurement_fidelity": self.measurement_fidelity,
            "reset_fidelity": self.reset_fidelity,
            "temperature_mk": self.temperature_mk,
            "native_gate_set": list(self.native_gate_set),
            "connectivity": [list(edge) for edge in self.connectivity],
            "pulse_timing_jitter_ns": self.pulse_timing_jitter_ns,
            "readout_duration_ns": self.readout_duration_ns,
            "gate_durations_ns": dict(self.gate_durations_ns),
            "gate_fidelities": dict(self.gate_fidelities),
        }


def summarize(profile) -> DeviceSummary:
    """Converts a native `riven_rust.DeviceProfile` into a plain,
    serializable `DeviceSummary`."""
    gate_durations = {g: profile.gate_duration_ns(g) for g in profile.native_gate_set}
    gate_fidelities = {g: profile.gate_fidelity(g) for g in profile.native_gate_set}
    return DeviceSummary(
        name=profile.name,
        num_qubits=profile.num_qubits,
        t1_us=profile.t1_us,
        t2_us=profile.t2_us,
        frequency_ghz=profile.frequency_ghz,
        measurement_fidelity=profile.measurement_fidelity,
        reset_fidelity=profile.reset_fidelity,
        temperature_mk=profile.temperature_mk,
        native_gate_set=list(profile.native_gate_set),
        connectivity=list(profile.connectivity),
        pulse_timing_jitter_ns=profile.pulse_timing_jitter_ns,
        readout_duration_ns=profile.readout_duration_ns,
        gate_durations_ns=gate_durations,
        gate_fidelities=gate_fidelities,
    )


def build_profile(preset: str, size: int = 4, cols: int | None = None):
    """Builds a native `DeviceProfile` from a preset name.

    `size` is `n` for the linear/all-to-all presets, or `rows` for
    `superconducting_transmon` (paired with `cols`, default square).
    """
    if preset not in PRESET_BUILDERS:
        raise ValueError(f"unknown hardware preset '{preset}' (expected one of {list(PRESET_BUILDERS)})")
    if preset == "superconducting_transmon":
        return riven_rust.superconducting_transmon(size, cols if cols is not None else size)
    return PRESET_BUILDERS[preset](size)


def list_presets() -> list[str]:
    return list(PRESET_BUILDERS)


NOISE_FIELDS = (
    "idle_decay",
    "coherent_over_rotation_rad",
    "leakage_prob_per_gate",
    "leakage_reset_prob_per_round",
    "drift_sigma_per_us",
    "correlated_error_groups",
    "crosstalk_strength_rad",
    "pulse_jitter_scale",
    "cosmic_ray_rate_per_shot",
    "gate_fidelity_errors",
    "readout_errors",
    "reset_errors",
    "thermal_excitation",
)


def build_noise_config(**kwargs) -> riven_rust.NoiseConfig:
    """Builds a native `NoiseConfig` (crosstalk, leakage, coherent
    over-rotation, drift, correlated-error groups, pulse timing jitter, and
    cosmic-ray bursts). Every field defaults to off.
    """
    unknown = set(kwargs) - set(NOISE_FIELDS)
    if unknown:
        raise ValueError(f"unknown noise field(s) {sorted(unknown)} (expected one of {NOISE_FIELDS})")
    return riven_rust.NoiseConfig(**kwargs)


@dataclass(frozen=True)
class NoiseSummary:
    """A serializable snapshot of a `NoiseConfig`, for reports and the UI's
    noise-configuration panel."""

    idle_decay: bool
    coherent_over_rotation_rad: float
    leakage_prob_per_gate: float
    leakage_reset_prob_per_round: float
    drift_sigma_per_us: float
    correlated_error_groups: list[tuple[list[int], float]]
    crosstalk_strength_rad: float
    pulse_jitter_scale: float
    cosmic_ray_rate_per_shot: float
    gate_fidelity_errors: bool = False
    readout_errors: bool = False
    reset_errors: bool = False
    thermal_excitation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "idle_decay": self.idle_decay,
            "coherent_over_rotation_rad": self.coherent_over_rotation_rad,
            "leakage_prob_per_gate": self.leakage_prob_per_gate,
            "leakage_reset_prob_per_round": self.leakage_reset_prob_per_round,
            "drift_sigma_per_us": self.drift_sigma_per_us,
            "correlated_error_groups": [(list(qubits), p) for qubits, p in self.correlated_error_groups],
            "crosstalk_strength_rad": self.crosstalk_strength_rad,
            "pulse_jitter_scale": self.pulse_jitter_scale,
            "cosmic_ray_rate_per_shot": self.cosmic_ray_rate_per_shot,
            "gate_fidelity_errors": self.gate_fidelity_errors,
            "readout_errors": self.readout_errors,
            "reset_errors": self.reset_errors,
            "thermal_excitation": self.thermal_excitation,
        }


def summarize_noise(noise) -> NoiseSummary:
    """Converts a native `riven_rust.NoiseConfig` into a plain, serializable
    `NoiseSummary`."""
    return NoiseSummary(
        idle_decay=noise.idle_decay,
        coherent_over_rotation_rad=noise.coherent_over_rotation_rad,
        leakage_prob_per_gate=noise.leakage_prob_per_gate,
        leakage_reset_prob_per_round=noise.leakage_reset_prob_per_round,
        drift_sigma_per_us=noise.drift_sigma_per_us,
        correlated_error_groups=list(noise.correlated_error_groups),
        crosstalk_strength_rad=noise.crosstalk_strength_rad,
        pulse_jitter_scale=noise.pulse_jitter_scale,
        cosmic_ray_rate_per_shot=noise.cosmic_ray_rate_per_shot,
        gate_fidelity_errors=noise.gate_fidelity_errors,
        readout_errors=noise.readout_errors,
        reset_errors=noise.reset_errors,
        thermal_excitation=noise.thermal_excitation,
    )
