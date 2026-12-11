"""Classical baseline algorithms operating through the `Problem` interface."""

from __future__ import annotations

import math

import numpy as np

from .problems import Problem


def brute_force(problem: Problem, max_enumerate: int = 200_000) -> tuple[np.ndarray, float]:
    """Exhaustive search capped at `max_enumerate` candidates."""
    best = None
    count = 0
    for sol in problem.all_solutions():
        count += 1
        if count > max_enumerate:
            raise ValueError(
                f"{problem.name}: enumeration exceeds max_enumerate={max_enumerate}, refusing to brute force"
            )
        val = problem.objective(sol)
        if best is None or val < best[1]:
            best = (sol.copy(), val)
    if best is None:
        raise ValueError(f"{problem.name}: all_solutions() yielded nothing")
    return best


def dynamic_programming(problem: Problem) -> tuple[np.ndarray, float]:
    """Delegates to `problem.exact_solution()`, raising `ValueError` if none is available."""
    exact = problem.exact_solution()
    if exact is None:
        raise ValueError(f"{problem.name} has no exact/DP solver at size={problem.size}")
    return exact


def simulated_annealing(
    problem: Problem,
    rng: np.random.Generator,
    iters: int = 2000,
    t0: float = 10.0,
    t_min: float = 1e-3,
    cooling: float = 0.995,
) -> tuple[np.ndarray, float]:
    current = problem.random_solution(rng)
    current_val = problem.objective(current)
    best, best_val = current.copy(), current_val
    t = t0
    for _ in range(iters):
        cand = problem.neighbor(current, rng)
        cand_val = problem.objective(cand)
        delta = cand_val - current_val
        if delta < 0 or rng.random() < math.exp(-delta / max(t, 1e-12)):
            current, current_val = cand, cand_val
            if current_val < best_val:
                best, best_val = current.copy(), current_val
        t = max(t_min, t * cooling)
    return best, best_val


def hill_climbing(
    problem: Problem, rng: np.random.Generator, iters: int = 2000, restarts: int = 1
) -> tuple[np.ndarray, float]:
    if restarts <= 0:
        raise ValueError("restarts must be > 0")
    best, best_val = None, None
    for _ in range(restarts):
        current = problem.random_solution(rng)
        current_val = problem.objective(current)
        for _ in range(iters):
            cand = problem.neighbor(current, rng)
            cand_val = problem.objective(cand)
            if cand_val <= current_val:
                current, current_val = cand, cand_val
        if best is None or current_val < best_val:
            best, best_val = current.copy(), current_val
    return best, best_val


def greedy(problem: Problem) -> tuple[np.ndarray, float]:
    sol = problem.greedy_solution()
    return sol, problem.objective(sol)


def genetic_algorithm(
    problem: Problem,
    rng: np.random.Generator,
    population_size: int = 40,
    generations: int = 100,
    elite: int = 4,
    mutation_rate: float = 0.2,
) -> tuple[np.ndarray, float]:
    pop = [problem.random_solution(rng) for _ in range(population_size)]

    def fitness(s: np.ndarray) -> float:
        return problem.objective(s)

    half = max(1, population_size // 2)
    for _ in range(generations):
        scored = sorted(pop, key=fitness)
        children = [s.copy() for s in scored[:elite]]
        while len(children) < population_size:
            a, b = scored[rng.integers(0, half)], scored[rng.integers(0, half)]
            child = problem.crossover(a, b, rng)
            if rng.random() < mutation_rate:
                child = problem.mutate(child, rng)
            children.append(child)
        pop = children
    best = min(pop, key=fitness)
    return best, fitness(best)
