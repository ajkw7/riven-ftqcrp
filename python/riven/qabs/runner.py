"""Runs classical and quantum(-inspired) algorithms on identical seeded
`(problem, size)` instances, recording runtime, objective value, feasibility,
and optimality gap against an exact solution when available.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from . import classical, quantum
from .problems import Problem

AlgoFn = Callable[[Problem, np.random.Generator], tuple[np.ndarray, float]]


@dataclass
class BenchmarkRecord:
    problem: str
    size: int
    seed: int
    algorithm: str
    category: str
    objective_value: float
    runtime_seconds: float
    optimality_gap: float | None
    feasible: bool
    error: str | None = None


ALGORITHMS: dict[str, tuple[str, AlgoFn]] = {
    "brute_force": ("classical", lambda problem, rng: classical.brute_force(problem)),
    "dynamic_programming": ("classical", lambda problem, rng: classical.dynamic_programming(problem)),
    "simulated_annealing": ("classical", lambda problem, rng: classical.simulated_annealing(problem, rng)),
    "hill_climbing": ("classical", lambda problem, rng: classical.hill_climbing(problem, rng)),
    "greedy": ("classical", lambda problem, rng: classical.greedy(problem)),
    "genetic_algorithm": ("classical", lambda problem, rng: classical.genetic_algorithm(problem, rng)),
    "qaoa": ("quantum", lambda problem, rng: quantum.qaoa(problem, seed=int(rng.integers(0, 2**31)))),
    "simulated_quantum_annealing": (
        "quantum",
        lambda problem, rng: quantum.simulated_quantum_annealing(problem, rng),
    ),
}


def run_one(
    problem: Problem,
    algorithm: str,
    seed: int,
    exact: tuple[Any, float] | None = None,
    _exact_computed: bool = False,
) -> BenchmarkRecord:
    category, fn = ALGORITHMS[algorithm]
    rng = np.random.default_rng(seed)
    error: str | None = None
    sol: np.ndarray | None = None
    value = math.nan
    start = time.perf_counter()
    try:
        sol, value = fn(problem, rng)
    except (ValueError, NotImplementedError) as exc:
        error = str(exc)
    elapsed = time.perf_counter() - start

    feasible = error is None and sol is not None and problem.is_feasible(sol)
    gap = None
    if error is None:
        resolved_exact = exact if _exact_computed else problem.exact_solution()
        if resolved_exact is not None:
            exact_val = resolved_exact[1]
            denom = abs(exact_val) if exact_val != 0 else 1.0
            gap = abs(value - exact_val) / denom

    return BenchmarkRecord(
        problem=problem.name,
        size=problem.size,
        seed=problem.seed,
        algorithm=algorithm,
        category=category,
        objective_value=value,
        runtime_seconds=elapsed,
        optimality_gap=gap,
        feasible=feasible,
        error=error,
    )


def run_suite(
    problem_factories: list[Callable[[int, int], Problem]],
    sizes: list[int],
    algorithms: list[str],
    seed: int = 0,
) -> list[BenchmarkRecord]:
    """Runs every `(problem_factory, size, algorithm)` combination on the same seed."""
    records = []
    for make_problem in problem_factories:
        for size in sizes:
            problem = make_problem(size, seed)
            exact = problem.exact_solution()
            for algo in algorithms:
                records.append(run_one(problem, algo, seed, exact=exact, _exact_computed=True))
    return records


def to_rows(records: list[BenchmarkRecord]) -> list[dict[str, Any]]:
    return [asdict(record) for record in records]
