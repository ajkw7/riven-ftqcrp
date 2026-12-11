"""Quantum Algorithm Benchmark Suite (`qabs`).

Compares classical optimization baselines (`classical.py`) against QAOA and
simulated quantum annealing (`quantum.py`) on identical seeded instances of
`Knapsack01`, `MaxCut`, and `TSP` (`problems.py`) via `runner.py`.
"""

from __future__ import annotations

from . import classical, problems, quantum, runner
from .problems import Knapsack01, MaxCut, Problem, TSP
from .runner import ALGORITHMS, BenchmarkRecord, run_one, run_suite

__all__ = [
    "classical",
    "problems",
    "quantum",
    "runner",
    "Problem",
    "Knapsack01",
    "MaxCut",
    "TSP",
    "ALGORITHMS",
    "BenchmarkRecord",
    "run_one",
    "run_suite",
]
