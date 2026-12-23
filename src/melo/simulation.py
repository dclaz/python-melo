"""Simulation utilities for the noise study.

These helpers ask how well mELO recovers the true interaction probabilities of
rock-paper-scissors-fire-water when outcomes are flipped with probability
``kappa``.  They generate controlled noisy data, the 25-pair test set with
known true probabilities, and Brier-score surfaces over the learning rates.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._data import MatchTable, parse_match_data
from .metrics import brier_score
from .tuning import fit_model

__all__ = [
    "RPSFW_NAMES",
    "rpsfw_true_probabilities",
    "simulate_rpsfw",
    "rpsfw_test_data",
    "true_probability_map",
    "brier_against_truth",
    "brier_surface",
    "noise_brier_curve",
    "NoiseCurveResult",
]

RPSFW_NAMES = ("ROCK", "PAPER", "SCISSORS", "FIRE", "WATER")


def rpsfw_true_probabilities(kappa: float = 0.0) -> np.ndarray:
    """True win-probability matrix of noisy rock-paper-scissors-fire-water.

    ``P[i, j]`` is the probability that throw ``i`` beats throw ``j`` under bit
    error rate ``kappa``: a deterministic win becomes ``1 - kappa`` and a
    deterministic loss becomes ``kappa``; self-matches are ``0.5``.
    """
    if not 0.0 <= kappa <= 0.5:
        raise ValueError(f"kappa must lie in [0, 0.5], got {kappa}")
    n = len(RPSFW_NAMES)
    det = np.zeros((n, n), dtype=np.float64)
    idx = {name: i for i, name in enumerate(RPSFW_NAMES)}
    wins = [
        ("PAPER", "ROCK"),
        ("PAPER", "WATER"),
        ("SCISSORS", "PAPER"),
        ("SCISSORS", "WATER"),
        ("ROCK", "SCISSORS"),
        ("ROCK", "WATER"),
        ("FIRE", "ROCK"),
        ("FIRE", "PAPER"),
        ("FIRE", "SCISSORS"),
        ("WATER", "FIRE"),
    ]
    for winner, loser in wins:
        det[idx[winner], idx[loser]] = 1.0
        det[idx[loser], idx[winner]] = 0.0
    p = det * (1.0 - 2.0 * kappa) + kappa
    np.fill_diagonal(p, 0.5)
    # keep exact complementarity against rounding
    p = 0.5 * (p + (1.0 - p.T))
    np.fill_diagonal(p, 0.5)
    return p


def simulate_rpsfw(
    n: int = 1000,
    kappa: float = 0.0,
    *,
    seed: int | np.integer | None = None,
    as_frame: bool = True,
) -> Any:
    """Simulate ``n`` noisy rock-paper-scissors-fire-water matches.

    Pairs of throws are drawn uniformly from all 25 ordered combinations;
    self-matches are draws (0.5), otherwise the outcome is Bernoulli with the
    true probability from :func:`rpsfw_true_probabilities`.  Rows are assigned
    ``time_index = 1..n``.
    """
    n = int(n)
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    P = rpsfw_true_probabilities(kappa)
    pairs = rng.integers(0, len(RPSFW_NAMES), size=(n, 2))
    i, j = pairs[:, 0], pairs[:, 1]
    outcomes = rng.random(n) < P[i, j]
    y = outcomes.astype(np.float64)
    y[i == j] = 0.5
    p1 = np.array([RPSFW_NAMES[k] for k in i], dtype=object)
    p2 = np.array([RPSFW_NAMES[k] for k in j], dtype=object)
    times = np.arange(1, n + 1, dtype=np.float64)
    if as_frame:
        import pandas as pd

        return pd.DataFrame(
            {"time_index": times.astype(np.int64), "throw_1": p1, "throw_2": p2, "outcome": y}
        )
    return MatchTable(times=times, player_1=p1, player_2=p2, outcome=y)


def rpsfw_test_data(kappa: float = 0.0, *, as_frame: bool = True) -> Any:
    """All 25 ordered throw pairs with their true win probability as outcome."""
    P = rpsfw_true_probabilities(kappa)
    n = len(RPSFW_NAMES)
    p1 = np.repeat(RPSFW_NAMES, n)
    p2 = np.tile(RPSFW_NAMES, n)
    y = P.reshape(-1).copy()
    times = np.arange(1, n * n + 1, dtype=np.float64)
    if as_frame:
        import pandas as pd

        return pd.DataFrame(
            {"time_index": times.astype(np.int64), "throw_1": p1, "throw_2": p2, "outcome": y}
        )
    return MatchTable(times=times, player_1=p1, player_2=p2, outcome=y)


def true_probability_map(kappa: float = 0.0) -> dict[tuple[str, str], float]:
    """True probabilities keyed by ``(throw_1, throw_2)``."""
    P = rpsfw_true_probabilities(kappa)
    return {
        (RPSFW_NAMES[i], RPSFW_NAMES[j]): float(P[i, j])
        for i in range(len(RPSFW_NAMES))
        for j in range(len(RPSFW_NAMES))
    }


def brier_against_truth(model: Any, test_data: Any) -> float:
    """Mean squared error between model predictions and true probabilities.

    ``test_data``'s outcome column holds the true probabilities (as produced by
    :func:`rpsfw_test_data <melo.simulation.rpsfw_test_data>`).
    """
    table = test_data if isinstance(test_data, MatchTable) else parse_match_data(test_data)
    predictions = model.predict_proba(
        table.player_1,
        table.player_2,
        player1_advantage=0.0,
    )
    return brier_score(table.outcome, predictions)


def brier_surface(
    data: Any,
    test_data: Any,
    eta_1_values: Iterable[float],
    eta_2_values: Iterable[float],
    *,
    k: int = 2,
    player1_advantage: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Brier score for every ``(eta_1, eta_2)`` pair.

    Returns a matrix ``S`` with shape ``(len(eta_1_values), len(eta_2_values))``.
    Every fit uses the same ``seed``, so the C-matrix initialisation is fixed
    across the grid.
    """
    table = data if isinstance(data, MatchTable) else parse_match_data(data)
    test = test_data if isinstance(test_data, MatchTable) else parse_match_data(test_data)
    eta_1s = list(eta_1_values)
    eta_2s = list(eta_2_values)
    out = np.empty((len(eta_1s), len(eta_2s)), dtype=np.float64)
    for i, eta_1 in enumerate(eta_1s):
        for j, eta_2 in enumerate(eta_2s):
            model = fit_model(
                table,
                model="melo",
                k=k,
                eta_1=float(eta_1),
                eta_2=float(eta_2),
                player1_advantage=player1_advantage,
                seed=seed,
            )
            out[i, j] = brier_against_truth(model, test)
    return out


@dataclass
class NoiseCurveResult:
    """Brier score averaged over replications for each ``(kappa, n)``."""

    kappas: np.ndarray
    sizes: np.ndarray
    brier: np.ndarray

    def to_frame(self) -> Any:
        import pandas as pd

        return pd.DataFrame(
            {
                "kappa": np.repeat(self.kappas, self.sizes.size),
                "n": np.tile(self.sizes, self.kappas.size),
                "brier": self.brier.ravel(),
            }
        )


def noise_brier_curve(
    kappas: Iterable[float],
    sizes: Iterable[int],
    *,
    k: int = 2,
    eta_1: float = 16.0,
    eta_2: float = 0.1,
    replications: int = 5,
    seed: int = 231,
) -> NoiseCurveResult:
    """Average Brier error against truth over noise level and sample size.

    For each ``kappa`` and ``n``, simulate ``replications`` noisy datasets, fit
    mELO, and score the 25-pair test set against the true probabilities (which
    are themselves ``1-kappa`` / ``kappa``).
    """
    kappas_arr = np.asarray(list(kappas), dtype=np.float64)
    sizes_arr = np.asarray(list(sizes), dtype=np.int64)
    out = np.empty((kappas_arr.size, sizes_arr.size), dtype=np.float64)
    for i, kappa in enumerate(kappas_arr):
        test = rpsfw_test_data(float(kappa), as_frame=False)
        for j, n in enumerate(sizes_arr):
            values = []
            for rep in range(int(replications)):
                rng_seed = int(seed) + 100_003 * rep + 131 * i + 17 * j
                data = simulate_rpsfw(int(n), float(kappa), seed=rng_seed, as_frame=False)
                model = fit_model(
                    data,
                    model="melo",
                    k=k,
                    eta_1=eta_1,
                    eta_2=eta_2,
                    seed=seed,
                )
                values.append(brier_against_truth(model, test))
            out[i, j] = float(np.mean(values))
    return NoiseCurveResult(kappas=kappas_arr, sizes=sizes_arr, brier=out)
