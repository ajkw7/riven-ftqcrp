"""Applies scheduling-driven noise channels (idle T1/T2 decay with drift,
coherent over-rotation, leakage, crosstalk, and cosmic-ray bursts) to the
dense C++ `DensityMatrix` backend via `riven_cpp.noise`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import riven_cpp


@dataclass
class DenseNoiseContext:
    t1_us: float
    t2_us: float
    idle_decay: bool = False
    coherent_over_rotation_rad: float = 0.0
    leakage_prob_per_gate: float = 0.0
    drift_sigma_per_us: float = 0.0
    crosstalk_strength_rad: float = 0.0
    cosmic_ray_rate_per_shot: float = 0.0
    # For each qubit that has idled, the factor on its T1 and T2.
    _drift_state: dict[int, float] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_device_and_noise(cls, device_summary, noise_summary) -> "DenseNoiseContext":
        return cls(
            t1_us=device_summary.t1_us,
            t2_us=device_summary.t2_us,
            idle_decay=noise_summary.idle_decay,
            coherent_over_rotation_rad=noise_summary.coherent_over_rotation_rad,
            leakage_prob_per_gate=noise_summary.leakage_prob_per_gate,
            drift_sigma_per_us=noise_summary.drift_sigma_per_us,
            crosstalk_strength_rad=noise_summary.crosstalk_strength_rad,
            cosmic_ray_rate_per_shot=noise_summary.cosmic_ray_rate_per_shot,
        )

    def reset_drift(self) -> None:
        self._drift_state.clear()

    def apply_gate_noise(self, dm, targets: list[int]) -> None:
        """Call immediately after applying an intended gate to `targets`."""
        if self.coherent_over_rotation_rad != 0.0:
            for q in targets:
                dm.apply_kraus(riven_cpp.noise.coherent_overrotation_kraus(self.coherent_over_rotation_rad), [q])
        if self.leakage_prob_per_gate > 0.0:
            for q in targets:
                dm.apply_kraus(riven_cpp.noise.leakage_kraus(self.leakage_prob_per_gate), [q])

    def apply_idle_noise(self, dm, qubit: int, idle_time_ns: float, rng: random.Random) -> None:
        """Applies thermal-relaxation Kraus noise for an idle window. Each
        qubit's T1 and T2 drift on their own, with its own idle time."""
        if not self.idle_decay or idle_time_ns <= 0.0:
            return
        elapsed_us = idle_time_ns / 1000.0
        drift = self._drift_state.get(qubit, 1.0)
        if self.drift_sigma_per_us > 0.0:
            drift = riven_cpp.noise.advance_drift(drift, elapsed_us, self.drift_sigma_per_us, rng.gauss(0.0, 1.0))
            self._drift_state[qubit] = drift
        t1 = self.t1_us * drift
        t2 = self.t2_us * drift
        dm.apply_kraus(riven_cpp.noise.thermal_relaxation_kraus(t1, t2, elapsed_us), [qubit])

    def apply_crosstalk(self, dm, q0: int, q1: int) -> None:
        """Call when `q0`, `q1` are simultaneously active (e.g. a two-qubit
        gate on `q0`'s device-adjacent partner while `q1` idles nearby)."""
        if self.crosstalk_strength_rad == 0.0:
            return
        dm.apply_kraus([riven_cpp.noise.crosstalk_zz_unitary(self.crosstalk_strength_rad)], [q0, q1])

    def maybe_trigger_cosmic_ray(self, dm, qubits: list[int], rng: random.Random, severity: float = 0.95) -> bool:
        """Call once per shot; returns whether a burst fired and was
        applied to every qubit in `qubits`."""
        if rng.random() >= self.cosmic_ray_rate_per_shot:
            return False
        for q in qubits:
            dm.apply_kraus(riven_cpp.noise.cosmic_ray_kraus(severity), [q])
        return True
