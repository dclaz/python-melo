"""Max-entropy Nash averaging (the paper's second contribution, Sect. 4).

The paper introduces *Nash averaging*: play a zero-sum meta-game on the
antisymmetric logit matrix ``A`` and evaluate each agent by its payoff against
the unique maximum-entropy Nash equilibrium.  Unlike Elo and uniform averaging,
max-entropy Nash is invariant to adding redundant copies of an agent or task
(P1).

The solver uses SciPy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["NashResult", "maxent_nash", "nash_averaging", "redundancy_example"]


class NashResult:
    """Result of solving for the maximum-entropy Nash equilibrium."""

    def __init__(
        self, probability: np.ndarray, nash_average: np.ndarray, A: np.ndarray, players=None
    ):
        self.probability = probability
        self.nash_average = nash_average
        self.A = A
        self.players = players

    @property
    def support(self) -> np.ndarray:
        """Indices of agents with non-negligible Nash probability."""
        return np.flatnonzero(self.probability > 1e-9)

    @property
    def entropy(self) -> float:
        p = self.probability[self.probability > 0]
        return float(-np.sum(p * np.log(p)))

    @property
    def regret(self) -> float:
        """Maximum positive unilateral payoff (zero at equilibrium)."""
        return float(max(0.0, np.max(self.A @ self.probability)))

    def as_dict(self) -> dict[Any, float]:
        """Map player name (or index) to Nash probability."""
        keys = self.players if self.players is not None else range(self.probability.size)
        return {key: float(p) for key, p in zip(keys, self.probability)}

    def __repr__(self) -> str:
        return (
            f"NashResult(entropy={self.entropy:.4f}, support={self.support.tolist()}, "
            f"regret={self.regret:.2e})"
        )


def maxent_nash(A, *, tol: float = 1e-10, players=None, maxiter: int = 2000) -> NashResult:
    """Maximum-entropy Nash equilibrium of an antisymmetric zero-sum game.

    Solves ``max H(p)`` subject to ``A p <= 0``, ``sum(p) = 1``, ``p >= 0``:
    entropy is concave and the constraints linear, so the solution is unique.

    Examples
    --------
    >>> import numpy as np
    >>> from melo.nash import maxent_nash
    >>> A = np.array([[0., 1., -1.], [-1., 0., 1.], [1., -1., 0.]])
    >>> [round(float(v), 3) for v in maxent_nash(A).probability]
    [0.333, 0.333, 0.333]
    """
    try:
        from scipy.optimize import linprog, minimize
    except ImportError as exc:  # pragma: no cover
        raise ImportError("maxent_nash needs scipy; install it with: pip install scipy") from exc

    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"A must be a square matrix, got shape {arr.shape}")
    if not np.allclose(arr, -arr.T, atol=1e-8):
        raise ValueError("A must be antisymmetric")
    n = arr.shape[0]
    if n == 0:
        return NashResult(np.zeros(0), np.zeros(0), arr, players)

    # Find a feasible Nash strategy first; uniform is feasible only for cyclic games.
    feasible = linprog(
        np.zeros(n),
        A_ub=arr,
        b_ub=np.zeros(n),
        A_eq=np.ones((1, n)),
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * n,
        method="highs",
    )
    if feasible.success and feasible.x is not None:
        p0 = np.clip(np.asarray(feasible.x, dtype=np.float64), 0.0, None)
        total = p0.sum()
        p0 = p0 / total if total > 0 else np.full(n, 1.0 / n)
    else:  # pragma: no cover - antisymmetric games always have value zero
        p0 = np.full(n, 1.0 / n)

    eps = 1e-300

    def objective(p: np.ndarray) -> float:
        pc = np.clip(p, eps, None)
        return float(np.sum(pc * np.log(pc)))

    def gradient(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, eps, None)
        return np.log(pc) + 1.0

    constraints = (
        {"type": "ineq", "fun": lambda p: -(arr @ p), "jac": lambda p: -arr},
        {"type": "eq", "fun": lambda p: np.sum(p) - 1.0, "jac": lambda p: np.ones(n)},
    )
    result = minimize(
        objective,
        p0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, None)] * n,
        constraints=constraints,
        options={"ftol": max(tol, 1e-15), "maxiter": int(maxiter)},
    )
    p = np.asarray(result.x, dtype=np.float64)
    p[p < 1e-10] = 0.0
    total = p.sum()
    if total <= 0:
        p = p0
    else:
        p /= total
    # one polishing projection: keep within simplex and clip tiny negatives
    p = np.clip(p, 0.0, None)
    p /= p.sum()
    return NashResult(p, arr @ p, arr, players)


def nash_averaging(A, *, players=None, tol: float = 1e-10) -> NashResult:
    """Alias for :func:`maxent_nash` returning the Nash average too."""
    return maxent_nash(A, players=players, tol=tol)


def redundancy_example():
    """Return the paper's redundant-copy example ``(A, A_redundant)``.

    ``A`` is a 3-player rock-paper-scissors logit matrix; ``A_redundant`` adds
    a second copy of agent C.  Max-entropy Nash gives ``(1/3, 1/3, 1/3)`` and
    ``(1/3, 1/3, 1/6, 1/6)`` respectively, so the redundant copy is split
    evenly and changes nobody's evaluation.
    """
    C = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
    A = np.array(
        [
            [0.0, 1.0, -1.0, -1.0],
            [-1.0, 0.0, 1.0, 1.0],
            [1.0, -1.0, 0.0, 0.0],
            [1.0, -1.0, 0.0, 0.0],
        ]
    )
    return C, A
