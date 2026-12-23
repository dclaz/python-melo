"""Diagnostics: calibration, prediction breakdowns and model summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._data import parse_match_data
from .metrics import accuracy, brier_score
from .models import ALPHA_ELO, BaseRatingModel, MELOModel, sigmoid

__all__ = [
    "CalibrationCurve",
    "calibration_curve",
    "reliability_table",
    "explain_prediction",
    "model_summary",
    "head_to_head",
]


@dataclass(frozen=True)
class CalibrationCurve:
    """Binned forecast reliability data."""

    bin_edges: np.ndarray
    mean_predicted: np.ndarray
    observed: np.ndarray
    counts: np.ndarray

    def to_frame(self) -> Any:
        """Return a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(
            {
                "bin_left": self.bin_edges[:-1][: self.mean_predicted.size],
                "bin_right": self.bin_edges[1:][: self.mean_predicted.size],
                "mean_predicted": self.mean_predicted,
                "observed": self.observed,
                "count": self.counts,
            }
        )


def calibration_curve(
    outcome: Any,
    prediction: Any,
    *,
    bins: int = 10,
    strategy: str = "uniform",
) -> CalibrationCurve:
    """Bin forecasts and compare with observed frequencies.

    ``strategy="uniform"`` uses equal-width probability bins; ``"quantile"``
    uses equal-count bins.  Empty bins are dropped.
    """
    y = np.asarray(outcome, dtype=np.float64).ravel()
    p = np.asarray(prediction, dtype=np.float64).ravel()
    if y.shape != p.shape:
        raise ValueError(f"outcome and prediction length mismatch: {y.size} vs {p.size}")
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], p[keep]
    if y.size == 0:
        raise ValueError("no finite predictions to calibrate")
    bins = int(bins)
    if bins < 1:
        raise ValueError("bins must be positive")
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, bins + 1)
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    elif strategy == "quantile":
        edges = np.quantile(p, np.linspace(0.0, 1.0, bins + 1))
        edges = np.unique(edges)
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(edges.size - 2, 0))
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    n_bins = edges.size - 1
    mean_pred = np.full(n_bins, np.nan)
    observed = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        mask = idx == b
        counts[b] = int(mask.sum())
        if counts[b]:
            mean_pred[b] = float(p[mask].mean())
            observed[b] = float(y[mask].mean())
    occupied = counts > 0
    return CalibrationCurve(
        bin_edges=edges,
        mean_predicted=mean_pred[occupied],
        observed=observed[occupied],
        counts=counts[occupied],
    )


def reliability_table(
    outcome: Any, prediction: Any, *, bins: int = 10, strategy: str = "uniform"
) -> Any:
    """Return :func:`calibration_curve` as a pandas DataFrame."""
    return calibration_curve(outcome, prediction, bins=bins, strategy=strategy).to_frame()


def explain_prediction(
    model: BaseRatingModel,
    player_1: str,
    player_2: str,
    *,
    player1_advantage: float | None = None,
) -> dict[str, float | str]:
    """Break one prediction into its additive components.

    The logit is ``alpha * (r_1 + advantage - r_2 + interaction)``.  For plain
    Elo the interaction term is zero.
    """
    r1 = model.rating(player_1)
    r2 = model.rating(player_2)
    adv = model.player1_advantage if player1_advantage is None else float(player1_advantage)
    interaction = 0.0
    if isinstance(model, MELOModel):
        interaction = model.advantage_for(player_1, player_2)
    logit = ALPHA_ELO * (r1.rating + adv - r2.rating + interaction)
    return {
        "player_1": player_1,
        "player_2": player_2,
        "rating_1": r1.rating,
        "rating_2": r2.rating,
        "rating_difference": r1.rating - r2.rating,
        "player1_advantage": adv,
        "interaction": float(interaction),
        "logit": float(logit),
        "probability": float(sigmoid(logit)),
    }


def model_summary(model: BaseRatingModel) -> dict[str, Any]:
    """A compact dictionary summarising a fitted model."""
    summary: dict[str, Any] = {
        "type": model.model_type,
        "players": len(model.players),
        "matches": int(model._games.sum() // 2),
        "log_loss": model.log_loss,
    }
    if model.predictions.size:
        summary["brier_score"] = brier_score(model.outcomes, model.predictions)
        summary["accuracy"] = accuracy(model.outcomes, model.predictions)
    if isinstance(model, MELOModel):
        summary["k"] = model.k
        summary["eta_1"] = model.eta_1
        summary["eta_2"] = model.eta_2
        A = model.advantage_matrix
        summary["advantage_rms"] = float(np.sqrt(np.mean(A**2)))
    else:
        summary["eta"] = getattr(model, "eta", None)
    return summary


def head_to_head(data: Any, player_a: str, player_b: str) -> dict[str, float | int]:
    """Observed head-to-head record between two players in a match table."""
    table = parse_match_data(data)
    a_wins = b_wins = draws = 0.0
    for p1, p2, y in zip(table.player_1, table.player_2, table.outcome):
        a_is_first = p1 == player_a and p2 == player_b
        b_is_first = p1 == player_b and p2 == player_a
        if not (a_is_first or b_is_first):
            continue
        if y == 0.5:
            draws += 1.0
        elif a_is_first:
            a_wins += float(y)
            b_wins += float(1.0 - y)
        else:
            b_wins += float(y)
            a_wins += float(1.0 - y)
    games = a_wins + b_wins + draws
    return {
        "games": int(round(games)),
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_rate": float(a_wins / games) if games else float("nan"),
    }
