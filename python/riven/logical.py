"""General CSS codes, circuit simulation, and computing with logical qubits.

Everything runs in ``riven_rust``; this module names the options and returns
plain Python data.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
from typing import Any, Sequence

from . import riven_rust
from .experiments import GenericThresholdPoint, _from_native_generic
from .riven_rust import AdaptiveDecoder, FaultModel, MatchingDecoder  # noqa: F401  (part of this module's API)

#: ``size`` is the code distance (torus side for ``toric``); the last two have a fixed size.
CSS_CODES = ("rotated_surface", "xzzx", "toric", "color_666", "hypergraph_product", "bivariate_bicycle")
CSS_DECODERS = ("bp_osd", "tensor_network", "neural")
LOGICAL_OPERATIONS = ("memory", "lattice_surgery", "movement", "distributed_memory")
BACKENDS = ("auto", "stabilizer", "statevector", "mps")
ONE_QUBIT_GATES = ("h", "x", "y", "z", "s", "sdg", "t", "tdg")
TWO_QUBIT_GATES = ("cnot", "cz", "swap")

Instruction = tuple[str, Sequence[int]]


@dataclass(frozen=True)
class CircuitNoise:
    """Error probability of each kind of location in a syndrome extraction circuit.

    ``None`` means the swept physical error rate. All faults are independent:

    - ``one_qubit``: X, Y or Z (a third each) after every Hadamard.
    - ``two_qubit``: one of the 15 two-qubit Paulis (equally likely) after every CNOT.
    - ``idle``: X, Y or Z on every data or ancilla qubit that a time step leaves alone.
    - ``reset``: a reset leaves 1 instead of 0.
    - ``measurement``: an outcome is reported wrongly.
    - ``data``: X, Y or Z on every data qubit once per round, before its first CNOT.
      Off by default. Alone it is code-capacity noise, with ``measurement`` phenomenological.

    The encoded state before the first round and the check and logical values after
    the last one are perfect, so rates describe the noisy rounds only.
    """

    one_qubit: float | None = None
    two_qubit: float | None = None
    idle: float | None = None
    reset: float | None = None
    measurement: float | None = None
    data: float = 0.0


def css_code_info(code: str, size: int = 3) -> dict[str, Any]:
    """Checks, logical operators and ``n``, ``k`` of a CSS code."""
    return riven_rust.css_code_info(code, size)


def run_css_sweep(
    code: str,
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    size: int = 3,
    decoder: str = "bp_osd",
    bias: float = 0.5,
) -> list[GenericThresholdPoint]:
    """Code-capacity sweep (perfect syndromes); any flipped logical qubit is a failure.

    ``bias`` is ``p_z / (p_x + p_y)``: 0.5 is depolarizing, ``inf`` pure dephasing.
    ``tensor_network`` and ``neural`` only accept small codes.
    """
    points = riven_rust.run_css_sweep(code, physical_error_rates, trials_per_point, seed, size, decoder, bias)
    return [_from_native_generic(p) for p in points]


def run_css_circuit_sweep(
    code: str,
    physical_error_rates: list[float],
    trials_per_point: int = 1_000,
    seed: int = 0,
    size: int = 3,
    rounds: int = 3,
    noise: CircuitNoise = CircuitNoise(),
) -> list[GenericThresholdPoint]:
    """Holds the logical qubits of a CSS code for ``rounds`` rounds of noisy syndrome extraction.

    One bare ancilla per check, X checks before Z checks, decoded with BP+OSD. Any
    flipped logical qubit is a failure. BP+OSD is not a minimum-weight decoder, so
    larger codes may suppress errors less than their distance allows; the distance-3
    color code cannot correct every single fault with bare ancillas.
    """
    points = riven_rust.run_css_circuit_sweep(code, physical_error_rates, trials_per_point, seed, size, rounds, astuple(noise))
    return [_from_native_generic(p) for p in points]


def simulate_circuit(
    num_qubits: int,
    instructions: Sequence[Instruction],
    seed: int = 0,
    shots: int = 1,
    backend: str = "auto",
    max_bond: int = 64,
) -> dict[str, Any]:
    """Runs a circuit of ``(name, qubits)`` pairs, e.g. ``("cnot", [0, 1])`` or ``("measure", [0])``.

    ``auto`` uses the stabilizer tableau for Clifford circuits, the state vector up
    to 16 qubits, and a matrix product state beyond; ``truncation_error`` is above
    zero if ``max_bond`` made the last one approximate.
    """
    return riven_rust.simulate_circuit(num_qubits, _native(instructions), seed, shots, backend, max_bond)


@dataclass(frozen=True)
class CircuitStep:
    bloch: list[list[float]]
    outcome: int | None


def trace_circuit(num_qubits: int, instructions: Sequence[Instruction], seed: int = 0, max_bond: int = 64) -> list[CircuitStep]:
    """Every qubit's Bloch vector before the first and after each instruction."""
    steps = riven_rust.trace_circuit_steps(num_qubits, _native(instructions), seed, max_bond)
    return [CircuitStep([list(v) for v in bloch], outcome) for bloch, outcome in steps]


def _native(instructions: Sequence[Instruction]) -> list[tuple[str, list[int]]]:
    return [(str(name), [int(q) for q in qubits]) for name, qubits in instructions]


def analyze_syndrome_faults(code: str, size: int = 3) -> dict[str, Any]:
    """Every single gate, reset or readout fault in one syndrome round, and the data error it leaves."""
    return riven_rust.analyze_syndrome_faults(code, size)


def run_logical_operation_sweep(
    operation: str,
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    distance: int = 3,
    rounds: int | None = None,
    measurement_error: float | None = None,
    bell_error: float = 0.0,
) -> list[GenericThresholdPoint]:
    """Failure rate of a logical operation on surface-code patches with noisy checks.

    ``memory`` holds one patch, ``lattice_surgery`` measures ``X_a X_b`` of two
    patches, ``movement`` shifts a patch past its own width, and
    ``distributed_memory`` splits a patch between two modules joined by Bell pairs
    of infidelity ``bell_error``. ``rounds`` defaults to the distance.
    """
    points = riven_rust.run_logical_operation_sweep(
        operation, physical_error_rates, trials_per_point, seed, distance, rounds, measurement_error, bell_error
    )
    return [_from_native_generic(p) for p in points]


def run_logical_operation_circuit_sweep(
    operation: str,
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    distance: int = 3,
    rounds: int | None = None,
    noise: CircuitNoise = CircuitNoise(),
    bell_error: float = 0.0,
) -> list[GenericThresholdPoint]:
    """``run_logical_operation_sweep`` with faults in every gate of the 8-step extraction circuit."""
    points = riven_rust.run_logical_operation_circuit_sweep(
        operation, physical_error_rates, trials_per_point, seed, distance, rounds, astuple(noise), bell_error
    )
    return [_from_native_generic(p) for p in points]


def logical_fault_models(
    operation: str,
    physical_error_rate: float,
    distance: int = 3,
    rounds: int | None = None,
    measurement_error: float | None = None,
    bell_error: float = 0.0,
    noise: CircuitNoise | None = None,
) -> tuple[FaultModel, FaultModel]:
    """The fault models behind the two sweeps above: faults seen by the X checks, then by the Z checks.

    Circuit-level if ``noise`` is given, else phenomenological. Use them to sample
    syndromes and as the prior of an ``AdaptiveDecoder``, which re-estimates the
    fault rates from the syndromes it decodes::

        prior, _ = logical_fault_models("memory", 0.02)
        decoder = AdaptiveDecoder(prior, memory_shots=4000, refresh=500)
        defects, flipped = device_model.sample(10_000, seed=1)
        guesses = decoder.decode_batch(defects)
    """
    return riven_rust.logical_fault_models(
        operation, physical_error_rate, distance, rounds, measurement_error, bell_error, None if noise is None else astuple(noise)
    )


def logical_cnot_action(method: str = "lattice_surgery", distance: int = 3) -> dict[str, list[str]]:
    """What a CNOT by ``lattice_surgery`` or ``braiding`` does to each logical operator."""
    return dict(zip(("Xc", "Zc", "Xt", "Zt"), riven_rust.logical_cnot_action(method, distance)))


def distill_15_to_1(p: float) -> dict[str, float]:
    """Acceptance probability and output error of one 15-to-1 magic-state round."""
    accept, output_error = riven_rust.distill_15_to_1(p)
    return {"accept": accept, "output_error": output_error}


def inject_t(theta: float, phi: float, faulty: bool = False, seed: int = 0) -> float:
    """Fidelity of a T gate by magic-state injection on the state with Bloch angles ``theta``, ``phi``.

    ``faulty`` puts a Z error on the magic state, which reaches the data and leaves ``cos(theta) ** 2``.
    """
    return riven_rust.inject_t(theta, phi, faulty, seed)


def simulate_t_injection(theta: float, phi: float, p: float, trials: int = 10_000, seed: int = 0) -> float:
    """Mean ``inject_t`` fidelity when each magic state has a Z error with probability ``p``."""
    return riven_rust.simulate_t_injection(theta, phi, p, trials, seed)


def bell_pairs_per_round(distance: int) -> int:
    """Bell pairs one round of ``distributed_memory`` consumes."""
    return riven_rust.bell_pairs_per_round(distance)


def estimate_resources(logical_qubits: int, t_gates: int, **machine: Any) -> dict[str, Any]:
    """Distance, physical qubits and run time of an algorithm (Litinski 2019 layouts).

    Keywords: ``toffoli_gates``, ``physical_error``, ``threshold``, ``cycle_seconds``,
    ``data_block`` ("compact", "intermediate", "fast"), ``factories``, ``failure_budget``.
    """
    return riven_rust.estimate_resources(logical_qubits, t_gates, **machine)
