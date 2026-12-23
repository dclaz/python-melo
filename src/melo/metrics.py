"""Forecast evaluation.

The paper scores predictions with Brier score and log-loss (cross-entropy).
Both may take fractional outcomes: a draw scored ``0.5`` is legitimate.

Argument order follows the rest of the Python ecosystem: ``outcome`` first,
``prediction`` second.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_TOL",
    "log_loss",
    "brier_score",
    "accuracy",
    "classification_error",
    "evaluate",
    "diebold_mariano",
]

DEFAULT_TOL = float(np.finfo(np.float64).epsneg)


def _pair(outcome: Any, prediction: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(outcome, dtype=np.float64).ravel()
    p = np.asarray(prediction, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError(
            f"outcome and prediction must be the same length, got {y.size} and {p.size}"
        )
    if y.size == 0:
        raise ValueError("cannot score an empty set of predictions")
    return y, p


def log_loss(outcome: Any, prediction: Any, tol: float = DEFAULT_TOL) -> float:
    """Mean binary cross-entropy.

    Parameters
    ----------
    outcome
        Observed results in ``[0, 1]``.
    prediction
        Forecast probabilities.
    tol
        Predictions are clipped to ``[tol, 1 - tol]``.  Raising it caps how much
        a single confident miss can dominate the average.
    """
    y, p = _pair(outcome, prediction)
    if not 0.0 <= tol < 0.5:
        raise ValueError(f"tol must lie in [0, 0.5), got {tol}")
    clipped = np.clip(p, tol, 1.0 - tol)
    return float(-np.sum(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)) / y.size)


def brier_score(outcome: Any, prediction: Any) -> float:
    """Mean squared error of forecast probabilities."""
    y, p = _pair(outcome, prediction)
    return float(np.mean((y - p) ** 2))


def accuracy(outcome: Any, prediction: Any) -> float:
    """Fraction of matches classified correctly.

    A forecast of at least ``0.5`` predicts a win for the first side, below
    ``0.5`` a loss.  Draws (``0.5``) are never a correct classification.
    """
    y, p = _pair(outcome, prediction)
    predicted_win = p >= 0.5
    return float(np.mean((predicted_win & (y == 1.0)) | (~predicted_win & (y == 0.0))))


def classification_error(outcome: Any, prediction: Any) -> float:
    """``1 - accuracy``."""
    return 1.0 - accuracy(outcome, prediction)


def evaluate(outcome: Any, prediction: Any, *, tol: float = DEFAULT_TOL) -> dict[str, float]:
    """Return log-loss, Brier score, accuracy and sample size together."""
    y, p = _pair(outcome, prediction)
    return {
        "n": float(y.size),
        "log_loss": log_loss(y, p, tol),
        "brier_score": brier_score(y, p),
        "accuracy": accuracy(y, p),
        "classification_error": classification_error(y, p),
    }


def diebold_mariano(
    loss_a: Any,
    loss_b: Any,
    *,
    horizon: int = 1,
    small_sample: bool = True,
) -> tuple[float, float]:
    """Diebold-Mariano test of equal predictive ability.

    Returns ``(statistic, two_sided_p_value)``.  A negative statistic means
    ``loss_a`` is smaller, i.e. the first model forecast better.
    """
    a = np.asarray(loss_a, dtype=np.float64).ravel()
    b = np.asarray(loss_b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"loss series must be the same length, got {a.size} and {b.size}")
    if a.size < 2:
        raise ValueError("need at least two observations")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    d = a - b
    n = d.size
    mean = float(np.mean(d))
    centred = d - mean
    variance = float(centred @ centred) / n
    for lag in range(1, horizon):
        variance += 2.0 * float(centred[lag:] @ centred[:-lag]) / n
    if variance <= 0.0:
        return 0.0, 1.0

    statistic = mean / math.sqrt(variance / n)
    if small_sample:
        correction = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
        statistic *= math.sqrt(max(correction, 0.0))
    p_value = math.erfc(abs(statistic) / math.sqrt(2.0))
    return statistic, p_value
