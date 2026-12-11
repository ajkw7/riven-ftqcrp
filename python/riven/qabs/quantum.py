"""Quantum and quantum-inspired algorithms for QUBO-backed problems.

- `qaoa`: circuit simulation on `riven_cpp.StateVector`, capped at
  `MAX_QAOA_QUBITS`.
- `simulated_quantum_annealing`: path-integral (Suzuki-Trotter) Monte Carlo
  annealer in NumPy.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from .problems import Problem

MAX_QAOA_QUBITS = 14


def _all_bitstrings(n: int) -> np.ndarray:
    """Bits for every basis state 0..2^n-1, MSB-first (qubit 0 = most
    significant bit), matching this codebase's qubit-indexing convention."""
    idx = np.arange(2**n)
    shifts = np.arange(n - 1, -1, -1)
    return (idx[:, None] >> shifts[None, :]) & 1


def qaoa(
    problem: Problem,
    p_layers: int = 2,
    seed: int = 0,
    maxiter: int = 150,
) -> tuple[np.ndarray, float]:
    qubo = problem.to_qubo()
    if qubo is None:
        raise ValueError(f"{problem.name} has no QUBO encoding in this suite; QAOA is unavailable")
    Q, offset = qubo
    n = Q.shape[0]
    if n > MAX_QAOA_QUBITS:
        raise ValueError(
            f"QAOA here uses dense state-vector simulation, capped at {MAX_QAOA_QUBITS} qubits (QUBO needs {n})"
        )

    from .. import riven_cpp

    bits = _all_bitstrings(n)
    costs = np.einsum("ij,jk,ik->i", bits, Q, bits) + offset

    def run_circuit(params: np.ndarray):
        gammas, betas = params[:p_layers], params[p_layers:]
        sv = riven_cpp.StateVector(n)
        for q in range(n):
            sv.apply_gate(riven_cpp.gates.H(), [q])
        for gamma, beta in zip(gammas, betas):
            amps = np.asarray(sv.amplitudes) * np.exp(-1j * gamma * costs)
            sv.set_amplitudes(amps)
            rx = riven_cpp.gates.Rx(2 * beta)
            for q in range(n):
                sv.apply_gate(rx, [q])
        return sv

    def expectation(params: np.ndarray) -> float:
        sv = run_circuit(params)
        probs = np.abs(np.asarray(sv.amplitudes)) ** 2
        return float(np.dot(probs, costs))

    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, math.pi, size=2 * p_layers)
    result_params = minimize(expectation, x0, method="COBYLA", options={"maxiter": maxiter}).x

    sv = run_circuit(result_params)
    probs = np.abs(np.asarray(sv.amplitudes)) ** 2
    best_idx = int(np.argmax(probs))
    full_bits = bits[best_idx]
    solution = problem.decode_qubo(full_bits)
    return solution, problem.objective(solution)


def simulated_quantum_annealing(
    problem: Problem,
    rng: np.random.Generator,
    sweeps: int = 200,
    replicas: int = 8,
    gamma0: float = 3.0,
    temp: float = 0.5,
) -> tuple[np.ndarray, float]:
    qubo = problem.to_qubo()
    if qubo is None:
        raise ValueError(
            f"{problem.name} has no QUBO encoding in this suite; simulated quantum annealing is unavailable"
        )
    Q, offset = qubo
    n = Q.shape[0]
    p = replicas
    state = rng.integers(0, 2, size=(p, n))
    q_sym = Q + Q.T
    q_diag = np.diag(Q)

    def bit_energy(b: np.ndarray) -> float:
        return float(b @ Q @ b + offset)

    for sweep in range(sweeps):
        gamma = max(gamma0 * (1 - sweep / sweeps), 1e-6)
        j_perp = -0.5 * temp * math.log(math.tanh(gamma / (p * temp)))
        for r in range(p):
            bits = state[r]
            for i in range(n):
                diff = 1 - 2 * int(bits[i])
                d_classical = (diff * float(q_sym[i] @ bits) + float(q_diag[i])) / p
                left = 1 if state[(r - 1) % p, i] else -1
                right = 1 if state[(r + 1) % p, i] else -1
                spin = 1 if bits[i] else -1
                d_coupling = 2.0 * j_perp * spin * (left + right)
                delta = d_classical + d_coupling
                if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-9)):
                    bits[i] ^= 1

    best_replica = min(range(p), key=lambda r: bit_energy(state[r]))
    full_bits = state[best_replica]
    solution = problem.decode_qubo(full_bits)
    return solution, problem.objective(solution)
