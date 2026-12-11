import numpy as np
import pytest

import riven
from riven.qabs import Knapsack01, MaxCut, TSP
from riven.qabs import classical, quantum


def test_knapsack_dp_matches_brute_force():
    problem = Knapsack01(size=10, seed=1)
    dp_sol, dp_val = classical.dynamic_programming(problem)
    bf_sol, bf_val = classical.brute_force(problem)
    assert dp_val == pytest.approx(bf_val)
    assert problem.is_feasible(dp_sol)


def test_knapsack_greedy_and_local_search_are_feasible_and_reasonable():
    problem = Knapsack01(size=12, seed=2)
    rng = np.random.default_rng(3)
    _, optimal_val = problem.exact_solution()
    for sol, val in [
        classical.greedy(problem),
        classical.simulated_annealing(problem, rng),
        classical.hill_climbing(problem, rng),
        classical.genetic_algorithm(problem, rng),
    ]:
        assert problem.is_feasible(sol)
        # objective is negative value; must be at least as good (>=) the
        # optimum in minimization terms, i.e. no algorithm can beat exact
        assert val >= optimal_val - 1e-9


def test_maxcut_exact_matches_brute_force_on_tiny_graph():
    problem = MaxCut(size=6, seed=4)
    exact_sol, exact_val = problem.exact_solution()
    bf_sol, bf_val = classical.brute_force(problem)
    assert exact_val == pytest.approx(bf_val)


def test_tsp_nearest_neighbor_beats_random_tour():
    problem = TSP(size=8, seed=5)
    rng = np.random.default_rng(6)
    greedy_sol, greedy_val = classical.greedy(problem)
    random_val = problem.objective(problem.random_solution(rng))
    assert greedy_val <= random_val
    exact_sol, exact_val = problem.exact_solution()
    assert exact_val <= greedy_val + 1e-9


def test_tsp_has_no_qubo_and_dp_raises_past_enumeration_size():
    problem = TSP(size=6, seed=7)
    assert problem.to_qubo() is None

    large_problem = TSP(size=10, seed=7)
    with pytest.raises(ValueError):
        classical.dynamic_programming(large_problem)


def test_qaoa_finds_a_reasonable_maxcut():
    problem = MaxCut(size=4, seed=8, edge_prob=0.8)
    sol, val = quantum.qaoa(problem, p_layers=3, seed=0, maxiter=200)
    exact_sol, exact_val = problem.exact_solution()
    assert exact_val <= val <= 0.0  # any real cut is <= 0 (negated cut weight)
    gap = abs(val - exact_val) / max(abs(exact_val), 1.0)
    assert gap < 0.6  # QAOA is a heuristic; this just checks it isn't broken


def test_qaoa_rejects_problem_without_qubo():
    problem = TSP(size=5, seed=9)
    with pytest.raises(ValueError):
        quantum.qaoa(problem)


def test_qaoa_rejects_oversized_qubo():
    problem = Knapsack01(size=40, seed=10)
    with pytest.raises(ValueError):
        quantum.qaoa(problem)


def test_simulated_quantum_annealing_is_feasible_on_knapsack():
    problem = Knapsack01(size=8, seed=11)
    rng = np.random.default_rng(12)
    sol, val = quantum.simulated_quantum_annealing(problem, rng, sweeps=60, replicas=6)
    assert problem.is_feasible(sol)


def test_run_suite_covers_full_grid_and_records_gaps():
    records = riven.qabs.run_suite(
        problem_factories=[Knapsack01],
        sizes=[6],
        algorithms=["brute_force", "greedy", "simulated_annealing"],
        seed=13,
    )
    assert len(records) == 3
    assert {r.algorithm for r in records} == {"brute_force", "greedy", "simulated_annealing"}
    for r in records:
        assert r.feasible
        assert r.runtime_seconds >= 0.0
        assert r.optimality_gap is not None
        assert r.optimality_gap >= -1e-9

    rows = riven.qabs.runner.to_rows(records)
    rows[0]["algorithm"] = "mutated"
    assert records[0].algorithm != "mutated"


def test_run_one_marks_infeasible_solution_false(monkeypatch):
    problem = Knapsack01(size=4, seed=1)
    infeasible_sol = np.ones(4, dtype=int)
    assert not problem.is_feasible(infeasible_sol)
    monkeypatch.setitem(
        riven.qabs.runner.ALGORITHMS,
        "always_infeasible",
        ("classical", lambda p, rng: (infeasible_sol, p.objective(infeasible_sol))),
    )
    rec = riven.qabs.run_one(problem, "always_infeasible", seed=0)
    assert rec.feasible is False
