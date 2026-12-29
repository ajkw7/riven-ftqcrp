import random

import pytest

import riven
from riven.dense_noise import DenseNoiseContext


def _fresh_density_matrix():
    sv = riven.riven_cpp.StateVector(1)
    return riven.riven_cpp.DensityMatrix.from_statevector(sv)


def test_idle_decay_reduces_fidelity_to_ideal():
    # |0> is T1 relaxation's own fixed point (excited_state_pop=0), so idle
    # decay from |0> alone wouldn't move it; apply H first so both T1 and T2
    # decay have something to actually perturb.
    ctx = DenseNoiseContext(t1_us=1.0, t2_us=1.0, idle_decay=True)
    rng = random.Random(1)
    ideal = _fresh_density_matrix()
    ideal.apply_gate(riven.riven_cpp.gates.H(), [0])
    dm = _fresh_density_matrix()
    dm.apply_gate(riven.riven_cpp.gates.H(), [0])
    ctx.apply_idle_noise(dm, 0, idle_time_ns=500.0, rng=rng)
    assert dm.fidelity(ideal) < 1.0


def test_idle_decay_disabled_is_a_no_op():
    ctx = DenseNoiseContext(t1_us=1.0, t2_us=1.0, idle_decay=False)
    rng = random.Random(1)
    ideal = _fresh_density_matrix()
    dm = _fresh_density_matrix()
    ctx.apply_idle_noise(dm, 0, idle_time_ns=500.0, rng=rng)
    assert dm.fidelity(ideal) == 1.0


def test_leakage_reduces_purity():
    ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, leakage_prob_per_gate=0.3)
    dm = _fresh_density_matrix()
    dm.apply_gate(riven.riven_cpp.gates.H(), [0])
    before = dm.purity()
    ctx.apply_gate_noise(dm, [0])
    assert dm.purity() < before


def test_coherent_overrotation_preserves_purity_but_changes_state():
    ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, coherent_over_rotation_rad=0.5)
    dm = _fresh_density_matrix()
    dm.apply_gate(riven.riven_cpp.gates.H(), [0])
    ideal = _fresh_density_matrix()
    ideal.apply_gate(riven.riven_cpp.gates.H(), [0])
    ctx.apply_gate_noise(dm, [0])
    assert dm.purity() > 0.999
    assert dm.fidelity(ideal) < 1.0


def test_crosstalk_entangles_the_pair():
    ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, crosstalk_strength_rad=0.7)
    sv = riven.riven_cpp.StateVector(2)
    sv.apply_gate(riven.riven_cpp.gates.H(), [0])
    sv.apply_gate(riven.riven_cpp.gates.H(), [1])
    dm = riven.riven_cpp.DensityMatrix.from_statevector(sv)
    ctx.apply_crosstalk(dm, 0, 1)
    reduced = dm.partial_trace([0])
    assert reduced.purity() < 0.999


def test_crosstalk_disabled_is_a_no_op():
    ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, crosstalk_strength_rad=0.0)
    sv = riven.riven_cpp.StateVector(2)
    sv.apply_gate(riven.riven_cpp.gates.H(), [0])
    sv.apply_gate(riven.riven_cpp.gates.H(), [1])
    ideal = riven.riven_cpp.DensityMatrix.from_statevector(sv)
    dm = riven.riven_cpp.DensityMatrix.from_statevector(sv)
    ctx.apply_crosstalk(dm, 0, 1)
    assert dm.fidelity(ideal) == pytest.approx(1.0, abs=1e-9)


def test_cosmic_ray_fires_when_rng_forces_it():
    ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, cosmic_ray_rate_per_shot=1.0)
    dm = _fresh_density_matrix()
    fired = ctx.maybe_trigger_cosmic_ray(dm, [0], rng=random.Random(1))
    assert fired
    assert dm.purity() < 0.9


def test_cosmic_ray_never_fires_at_zero_rate():
    ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, cosmic_ray_rate_per_shot=0.0)
    dm = _fresh_density_matrix()
    fired = ctx.maybe_trigger_cosmic_ray(dm, [0], rng=random.Random(1))
    assert not fired
    assert dm.purity() == 1.0


def test_from_device_and_noise_builds_matching_context():
    device = riven.hardware.build_profile("superconducting_transmon", size=1, cols=2)
    noise = riven.hardware.build_noise_config(idle_decay=True, crosstalk_strength_rad=0.2)
    device_summary = riven.hardware.summarize(device)
    noise_summary = riven.hardware.summarize_noise(noise)
    ctx = DenseNoiseContext.from_device_and_noise(device_summary, noise_summary)
    assert ctx.t1_us == device_summary.t1_us
    assert ctx.idle_decay is True
    assert ctx.crosstalk_strength_rad == 0.2


def test_drift_is_separate_for_each_qubit():
    def t2_factors(idle_qubits):
        ctx = DenseNoiseContext(t1_us=100.0, t2_us=100.0, idle_decay=True, drift_sigma_per_us=0.05)
        rng = random.Random(3)
        dm = riven.riven_cpp.DensityMatrix.from_statevector(riven.riven_cpp.StateVector(3))
        for q in idle_qubits:
            ctx.apply_idle_noise(dm, q, idle_time_ns=1000.0, rng=rng)
        return ctx, dict(ctx._drift_state)

    ctx, drift = t2_factors([0, 1, 2, 1])
    assert set(drift) == {0, 1, 2}
    assert len(set(drift.values())) == 3
    # The first qubit is not affected by what the others do afterwards.
    assert drift[0] == t2_factors([0])[1][0]
    ctx.reset_drift()
    assert not ctx._drift_state
