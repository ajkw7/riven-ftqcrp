"""Problem instances for the Quantum Algorithm Benchmark Suite (`qabs`).

Each problem is generated deterministically from `(size, seed)` and exposes
an unconstrained minimization `objective` along with local-search, crossover,
and greedy-construction hooks. `Knapsack01` and `MaxCut` expose `to_qubo()`.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class Problem(ABC):
    name: str

    def __init__(self, size: int, seed: int):
        self.size = size
        self.seed = seed

    @abstractmethod
    def random_solution(self, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def objective(self, solution: np.ndarray) -> float:
        """Value to MINIMIZE. Infeasible solutions must already be penalized."""

    @abstractmethod
    def neighbor(self, solution: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One random local move, for hill-climbing / simulated annealing."""

    @abstractmethod
    def mutate(self, solution: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def crossover(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...

    @abstractmethod
    def greedy_solution(self) -> np.ndarray:
        """A problem-specific constructive heuristic (not a local search)."""

    def is_feasible(self, solution: np.ndarray) -> bool:
        return True

    def all_solutions(self):
        raise NotImplementedError(f"{self.name} does not support enumeration")

    def exact_solution(self) -> Optional[tuple]:
        """Returns `(solution, objective)` if an exact solver is available."""
        return None

    def to_qubo(self) -> Optional[tuple[np.ndarray, float]]:
        """Returns `(Q, offset)` for QUBO-backed problems, or `None`."""
        return None

    def decode_qubo(self, full_bits: np.ndarray) -> np.ndarray:
        """Strips any QUBO slack bits back to the problem's solution encoding."""
        return full_bits[: self.size]


def _all_bit_solutions(n: int):
    for combo in itertools.product([0, 1], repeat=n):
        yield np.array(combo)


class Knapsack01(Problem):
    """0/1 knapsack: choose a subset of items maximizing total value subject
    to a weight capacity. `objective` is unconstrained (any capacity
    overflow is penalized past the best achievable value, so minimizing it
    without a hard feasibility check never prefers an infeasible bitstring
    once the penalty dominates)."""

    name = "knapsack01"

    def __init__(self, size: int, seed: int):
        super().__init__(size, seed)
        rng = np.random.default_rng(seed)
        self.weights = rng.integers(1, 50, size=size).astype(float)
        self.values = rng.integers(1, 100, size=size).astype(float)
        self.capacity = float(int(0.5 * self.weights.sum()))
        self.penalty = float(self.values.sum() + 1.0)

    def _weight(self, bits: np.ndarray) -> float:
        return float(np.dot(bits, self.weights))

    def _value(self, bits: np.ndarray) -> float:
        return float(np.dot(bits, self.values))

    def is_feasible(self, bits: np.ndarray) -> bool:
        return self._weight(bits) <= self.capacity

    def objective(self, bits: np.ndarray) -> float:
        overflow = max(0.0, self._weight(bits) - self.capacity)
        return -self._value(bits) + self.penalty * overflow

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.size)

    def neighbor(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        i = rng.integers(0, self.size)
        out = bits.copy()
        out[i] ^= 1
        return out

    def mutate(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.neighbor(bits, rng)

    def crossover(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mask = rng.integers(0, 2, size=self.size).astype(bool)
        return np.where(mask, a, b)

    def greedy_solution(self) -> np.ndarray:
        ratio = self.values / self.weights
        order = np.argsort(-ratio)
        bits = np.zeros(self.size, dtype=int)
        remaining = self.capacity
        for i in order:
            if self.weights[i] <= remaining:
                bits[i] = 1
                remaining -= self.weights[i]
        return bits

    def all_solutions(self):
        return _all_bit_solutions(self.size)

    def exact_solution(self) -> tuple:
        """Standard 0/1-knapsack dynamic program over integer capacity."""
        cap = int(self.capacity)
        n = self.size
        w = self.weights.astype(int)
        v = self.values
        dp = np.zeros((n + 1, cap + 1))
        keep = np.zeros((n + 1, cap + 1), dtype=bool)
        for i in range(1, n + 1):
            wi, vi = w[i - 1], v[i - 1]
            for c in range(cap + 1):
                without = dp[i - 1, c]
                if wi <= c and dp[i - 1, c - wi] + vi > without:
                    dp[i, c] = dp[i - 1, c - wi] + vi
                    keep[i, c] = True
                else:
                    dp[i, c] = without
        bits = np.zeros(n, dtype=int)
        c = cap
        for i in range(n, 0, -1):
            if keep[i, c]:
                bits[i - 1] = 1
                c -= w[i - 1]
        return bits, self.objective(bits)

    def to_qubo(self) -> Optional[tuple[np.ndarray, float]]:
        """Lucas-style QUBO: minimize -value(x) plus a quadratic penalty on
        the capacity constraint, enforced exactly (not just discouraged) via
        binary slack bits s such that weight(x) + slack(s) == capacity."""
        cap = int(round(self.capacity))
        if cap <= 0:
            return None
        n = self.size
        n_slack = max(1, cap.bit_length())
        total = n + n_slack
        Q = np.zeros((total, total))
        for i in range(n):
            Q[i, i] += -self.values[i]

        lam = self.penalty
        coeffs = list(self.weights) + [2.0**k for k in range(n_slack)]
        for a in range(total):
            for b in range(total):
                if a == b:
                    Q[a, a] += lam * (coeffs[a] ** 2 - 2 * cap * coeffs[a])
                else:
                    Q[a, b] += lam * coeffs[a] * coeffs[b]
        offset = lam * cap**2
        return Q, offset

    def decode_qubo(self, full_bits: np.ndarray) -> np.ndarray:
        return full_bits[: self.size]


class MaxCut(Problem):
    """Weighted Max-Cut on a random graph: partition nodes into two sets
    maximizing total crossing edge weight. `objective` is the negated cut
    weight (minimizing it maximizes the cut); every bitstring is feasible."""

    name = "maxcut"

    def __init__(self, size: int, seed: int, edge_prob: float = 0.5):
        super().__init__(size, seed)
        rng = np.random.default_rng(seed)
        self.edges: list[tuple[int, int, float]] = [
            (i, j, float(rng.uniform(0.5, 1.5)))
            for i in range(size)
            for j in range(i + 1, size)
            if rng.random() < edge_prob
        ]
        if not self.edges and size >= 2:
            self.edges = [(0, 1, 1.0)]

    def objective(self, bits: np.ndarray) -> float:
        cut = sum(w for i, j, w in self.edges if bits[i] != bits[j])
        return -cut

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, 2, size=self.size)

    def neighbor(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        i = rng.integers(0, self.size)
        out = bits.copy()
        out[i] ^= 1
        return out

    def mutate(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.neighbor(bits, rng)

    def crossover(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mask = rng.integers(0, 2, size=self.size).astype(bool)
        return np.where(mask, a, b)

    def greedy_solution(self) -> np.ndarray:
        """Sequential greedy: place each node on whichever side cuts more
        weight against already-placed nodes (`0..i-1`)."""
        bits = np.zeros(self.size, dtype=int)
        for i in range(self.size):
            gain0 = sum(
                w for a, b, w in self.edges
                if (a == i and b < i and bits[b] == 1) or (b == i and a < i and bits[a] == 1)
            )
            gain1 = sum(
                w for a, b, w in self.edges
                if (a == i and b < i and bits[b] == 0) or (b == i and a < i and bits[a] == 0)
            )
            bits[i] = 1 if gain1 > gain0 else 0
        return bits

    def all_solutions(self):
        return _all_bit_solutions(self.size)

    def exact_solution(self) -> Optional[tuple]:
        if self.size > 20:
            return None
        best = None
        for bits in self.all_solutions():
            val = self.objective(bits)
            if best is None or val < best[1]:
                best = (bits, val)
        return best

    def to_qubo(self) -> tuple[np.ndarray, float]:
        n = self.size
        Q = np.zeros((n, n))
        for i, j, w in self.edges:
            Q[i, i] -= w
            Q[j, j] -= w
            Q[i, j] += w
            Q[j, i] += w
        return Q, 0.0


class TSP(Problem):
    """Symmetric Euclidean TSP on random 2D points. Solutions are permutations
    of `0..size-1` and `objective` is the closed-tour length.
    """

    name = "tsp"

    def __init__(self, size: int, seed: int):
        super().__init__(size, seed)
        rng = np.random.default_rng(seed)
        self.coords = rng.uniform(0, 100, size=(size, 2))
        self._dist = np.linalg.norm(self.coords[:, None, :] - self.coords[None, :, :], axis=-1)

    def tour_length(self, perm: np.ndarray) -> float:
        idx = np.asarray(perm)
        return float(self._dist[idx, np.roll(idx, -1)].sum())

    def objective(self, perm: np.ndarray) -> float:
        return self.tour_length(perm)

    def random_solution(self, rng: np.random.Generator) -> np.ndarray:
        perm = np.arange(self.size)
        rng.shuffle(perm)
        return perm

    def neighbor(self, perm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """2-opt move: reverse a random contiguous segment."""
        out = perm.copy()
        if self.size < 2:
            return out
        i, j = sorted(rng.choice(self.size, size=2, replace=False))
        out[i : j + 1] = out[i : j + 1][::-1]
        return out

    def mutate(self, perm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return self.neighbor(perm, rng)

    def crossover(self, a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Order crossover (OX): keep a contiguous slice from `a`, fill the
        rest in `b`'s relative order."""
        n = self.size
        if n < 2:
            return a.copy()
        i, j = sorted(rng.choice(n, size=2, replace=False))
        child = -np.ones(n, dtype=int)
        child[i : j + 1] = a[i : j + 1]
        used = set(child[i : j + 1].tolist())
        fill = [c for c in b if c not in used]
        pos = [k for k in range(n) if child[k] == -1]
        for p, val in zip(pos, fill):
            child[p] = val
        return child

    def greedy_solution(self) -> np.ndarray:
        """Nearest-neighbor construction starting from city 0."""
        n = self.size
        visited = [0]
        remaining = set(range(1, n))
        while remaining:
            last = visited[-1]
            nxt = min(remaining, key=lambda c: self._dist[last, c])
            visited.append(nxt)
            remaining.remove(nxt)
        return np.array(visited)

    def all_solutions(self):
        for perm in itertools.permutations(range(1, self.size)):
            yield np.array([0] + list(perm))

    def exact_solution(self) -> Optional[tuple]:
        if self.size > 9:
            return None
        best = None
        for perm in self.all_solutions():
            val = self.objective(perm)
            if best is None or val < best[1]:
                best = (perm, val)
        return best


PROBLEMS: dict[str, type[Problem]] = {
    "knapsack01": Knapsack01,
    "maxcut": MaxCut,
    "tsp": TSP,
}
