import math

import numpy as np
import pytest

from riven import riven_cpp as rc


def test_hadamard_gives_uniform_superposition():
    sv = rc.StateVector(1)
    sv.apply_gate(rc.gates.H(), [0])
    probs = sv.probabilities()
    assert probs == pytest.approx([0.5, 0.5])


def test_bell_state_correlated():
    sv = rc.StateVector(2)
    sv.apply_gate(rc.gates.H(), [0])
    sv.apply_gate(rc.gates.CNOT(), [0, 1])
    probs = sv.probabilities()
    assert probs == pytest.approx([0.5, 0.0, 0.0, 0.5], abs=1e-9)


def test_statevector_matches_numpy_kron_reference():
    # Cross-check apply_gate against an explicit numpy Kronecker-product
    # simulation for a 3-qubit circuit with H and S gates.
    n = 3
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1.0

    def embed(mat, qubits):
        # Same qubit-0-is-MSB convention as the C++ core.
        ops = [np.eye(2, dtype=complex)] * n
        if len(qubits) == 1:
            ops[qubits[0]] = mat
            full = ops[0]
            for o in ops[1:]:
                full = np.kron(full, o)
            return full
        # Only used for adjacent 2-qubit gates in this test.
        raise NotImplementedError

    H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)

    psi = embed(H, [0]) @ psi
    psi = embed(S, [1]) @ psi
    psi = embed(H, [2]) @ psi

    sv = rc.StateVector(n)
    sv.apply_gate(rc.gates.H(), [0])
    sv.apply_gate(rc.gates.S(), [1])
    sv.apply_gate(rc.gates.H(), [2])

    np.testing.assert_allclose(sv.amplitudes, psi, atol=1e-10)


def test_measurement_collapses_and_probability_is_one():
    rng = rc.Rng(12345)
    sv = rc.StateVector(1)
    sv.apply_gate(rc.gates.H(), [0])
    outcome = sv.measure(0, rng)
    assert sv.probability(0, outcome) == pytest.approx(1.0)
    assert sv.probability(0, 1 - outcome) == pytest.approx(0.0)


def test_density_matrix_from_statevector_is_pure():
    sv = rc.StateVector(2)
    sv.apply_gate(rc.gates.H(), [0])
    sv.apply_gate(rc.gates.CNOT(), [0, 1])
    dm = rc.DensityMatrix.from_statevector(sv)
    assert dm.trace() == pytest.approx(1.0)
    assert dm.purity() == pytest.approx(1.0)
    assert dm.fidelity(dm) == pytest.approx(1.0)


def test_bit_flip_kraus_reduces_fidelity_as_expected():
    sv = rc.StateVector(1)
    ideal = rc.DensityMatrix.from_statevector(sv)
    noisy = rc.DensityMatrix.from_statevector(sv)
    p = 0.25
    noisy.apply_kraus(rc.noise.bit_flip_kraus(p), [0])
    assert noisy.trace() == pytest.approx(1.0)
    assert noisy.fidelity(ideal) == pytest.approx(1.0 - p, abs=1e-9)


def test_depolarizing_channel_preserves_trace_and_reduces_purity():
    sv = rc.StateVector(1)
    sv.apply_gate(rc.gates.H(), [0])
    dm = rc.DensityMatrix.from_statevector(sv)
    dm.apply_kraus(rc.noise.depolarizing_kraus(0.5), [0])
    assert dm.trace() == pytest.approx(1.0, abs=1e-9)
    assert dm.purity() < 1.0


def test_partial_trace_of_bell_pair_is_maximally_mixed():
    sv = rc.StateVector(2)
    sv.apply_gate(rc.gates.H(), [0])
    sv.apply_gate(rc.gates.CNOT(), [0, 1])
    dm = rc.DensityMatrix.from_statevector(sv)
    reduced = dm.partial_trace([0])
    mat = np.array(reduced.matrix)
    np.testing.assert_allclose(mat, np.eye(2) * 0.5, atol=1e-9)


def test_thermal_relaxation_requires_t2_le_2t1():
    with pytest.raises(Exception):
        rc.noise.thermal_relaxation_kraus(t1=1.0, t2=3.0, gate_time=0.1)


def test_thermal_relaxation_kraus_are_trace_preserving():
    kraus_ops = rc.noise.thermal_relaxation_kraus(t1=50e-6, t2=30e-6, gate_time=1e-6)
    total = sum(np.array(k).conj().T @ np.array(k) for k in kraus_ops)
    np.testing.assert_allclose(total, np.eye(2), atol=1e-9)


def test_toffoli_flips_target_only_when_both_controls_set():
    sv = rc.StateVector(3)
    sv.apply_gate(rc.gates.X(), [0])
    sv.apply_gate(rc.gates.X(), [1])
    sv.apply_gate(rc.gates.Toffoli(), [0, 1, 2])
    probs = sv.probabilities()
    # |110> should have flipped to |111>, i.e. index 0b111 = 7.
    assert probs[7] == pytest.approx(1.0, abs=1e-9)
