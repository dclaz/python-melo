"""Hyperparameter search and optimisation.

A typical workflow optimises Elo's ``(eta, player1_advantage)`` and mELO's
``(eta_1, eta_2, player1_advantage)`` by minimising validation log-loss.  Use
:func:`optimize_hyperparameters` (SciPy optimiser) or :func:`grid_search`
(exhaustive Cartesian grid).  Every evaluation is causal: the model predicts
each match before updating on it, so a fit can be scored on any slice of its
own matches without leakage.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._data import MatchTable, parse_match_data
from .metrics import DEFAULT_TOL, diebold_mariano, evaluate
from .models import EloModel, MELOModel

__all__ = [
    "TuningResult",
    "OptimizationResult",
    "grid_search",
    "optimize_hyperparameters",
    "fit_model",
    "refit_best",
    "BacktestResult",
    "walk_forward",
    "ModelComparison",
    "compare_models",
    "DEFAULT_ELO_NAMES",
    "DEFAULT_MELO_NAMES",
]

DEFAULT_ELO_NAMES = ("eta", "player1_advantage")
DEFAULT_MELO_NAMES = ("eta_1", "eta_2", "player1_advantage")
_METRIC_KEYS = {"n", "log_loss", "brier_score", "accuracy", "classification_error"}
_MAXIMISE = frozenset({"accuracy"})


def _normalise_model_type(model: str) -> str:
    key = str(model).strip().lower()
    if key in ("elo", "ELO".lower()):
        return "elo"
    if key in ("melo", "mELO".lower()):
        return "melo"
    raise ValueError("model must be 'elo' or 'melo'")


def _eval_indices(n: int, evaluation: Any) -> np.ndarray:
    if evaluation is None:
        return np.arange(n, dtype=np.int64)
    if isinstance(evaluation, slice):
        return np.arange(n, dtype=np.int64)[evaluation]
    if isinstance(evaluation, (tuple, list, np.ndarray)) and len(evaluation) == 2:
        start, stop = evaluation
        if isinstance(start, (int, np.integer)) and isinstance(stop, (int, np.integer)):
            return np.arange(n, dtype=np.int64)[int(start) : int(stop)]
    mask = np.asarray(evaluation)
    if mask.dtype == bool and mask.shape == (n,):
        return np.flatnonzero(mask).astype(np.int64)
    arr = np.asarray(evaluation, dtype=np.int64).ravel()
    if arr.ndim == 1 and arr.size and arr.min() >= 0 and arr.max() < n:
        return arr
    raise ValueError("evaluation must be None, a slice, a (start, stop) pair, or indices")


def fit_model(data: Any, *, model: str = "melo", **params: Any) -> EloModel | MELOModel:
    """Construct and fit a fresh Elo or mELO model."""
    kind = _normalise_model_type(model)
    table = data if isinstance(data, MatchTable) else parse_match_data(data)
    allowed = {
        "elo": {"eta", "player1_advantage", "initial_rating", "initial_ratings"},
        "melo": {
            "k",
            "eta_1",
            "eta_2",
            "player1_advantage",
            "initial_rating",
            "seed",
            "initial_c_matrix",
            "initial_ratings",
            "c_decay",
            "max_c_norm",
        },
    }[kind]
    unknown = set(params) - allowed
    if unknown:
        raise TypeError(f"unknown {kind} parameter(s): {sorted(unknown)}")
    p1_adv = params.get("player1_advantage", 0.0)
    if kind == "elo":
        instance: EloModel | MELOModel = EloModel(
            initial_rating=params.get("initial_rating", 0.0),
            eta=params.get("eta", 16.0),
            player1_advantage=float(np.asarray(p1_adv).ravel()[0]),
            save_history=False,
        )
        instance.fit(
            table,
            player1_advantage=p1_adv,
            save_history=False,
            initial_ratings=params.get("initial_ratings"),
        )
    else:
        seed = params.get("seed", 0)
        instance = MELOModel(
            k=params.get("k", 1),
            initial_rating=params.get("initial_rating", 0.0),
            eta_1=params.get("eta_1", 16.0),
            eta_2=params.get("eta_2", 1.0),
            player1_advantage=float(np.asarray(p1_adv).ravel()[0]),
            c_decay=params.get("c_decay", 0.0),
            max_c_norm=params.get("max_c_norm"),
            seed=seed,
            save_history=False,
        )
        instance.fit(
            table,
            player1_advantage=p1_adv,
            save_history=False,
            initial_ratings=params.get("initial_ratings"),
            initial_c_matrix=params.get("initial_c_matrix"),
            seed=seed,
        )
    return instance


def _score_result(
    predictions: np.ndarray, outcomes: np.ndarray, metric: str
) -> tuple[float, dict[str, float]]:
    scores = evaluate(outcomes, predictions)
    if metric not in scores or metric == "n":
        raise ValueError(f"unknown metric {metric!r}; choose from log_loss, brier_score, accuracy")
    return float(scores[metric]), scores


@dataclass
class TuningResult:
    """Every configuration tried, scored on the evaluation matches."""

    rows: list[dict[str, Any]]
    metric: str
    model: str = "melo"
    best_model: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        reverse = self.metric in _MAXIMISE
        self.rows.sort(key=lambda row: row[self.metric], reverse=reverse)

    @property
    def best(self) -> dict[str, Any]:
        """Best row: parameters and metrics together."""
        return self.rows[0]

    @property
    def best_params(self) -> dict[str, Any]:
        """Best configuration's model parameters only."""
        return {k: v for k, v in self.rows[0].items() if k not in _METRIC_KEYS}

    @property
    def best_score(self) -> float:
        """Best value of :attr:`metric`."""
        return float(self.rows[0][self.metric])

    def top(self, n: int = 10) -> list[dict[str, Any]]:
        """The ``n`` best configurations."""
        return self.rows[:n]

    def sensitivity(self, key: str) -> list[tuple[Any, float]]:
        """Best score achievable for each value of one parameter."""
        if key not in self.rows[0]:
            raise KeyError(f"{key!r} was not part of the grid")
        best: dict[Any, float] = {}
        maximize = self.metric in _MAXIMISE
        for row in self.rows:
            value, score = row[key], float(row[self.metric])
            if value not in best or (score > best[value] if maximize else score < best[value]):
                best[value] = score
        ordered = sorted(best.items(), key=lambda kv: kv[1], reverse=maximize)
        return [(value, float(score)) for value, score in ordered]

    def to_frame(self) -> Any:
        """Return results as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.best_params.items())
        return (
            f"TuningResult({len(self.rows)} configs, best {self.metric}="
            f"{self.best_score:.4f} at {params})"
        )


def _expand_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def grid_search(
    data: Any,
    grid: Mapping[str, Sequence[Any]],
    *,
    model: str = "melo",
    base_params: Mapping[str, Any] | None = None,
    metric: str = "log_loss",
    evaluation: Any = None,
    keep_best_model: bool = True,
) -> TuningResult:
    """Exhaustively evaluate a Cartesian grid on a match slice.

    Parameters
    ----------
    data
        Match data (DataFrame/array/mapping/MatchTable).
    grid
        Mapping from parameter name to candidate values, e.g.
        ``{"k": [1, 2], "eta_2": [0.05, 0.1, 0.2]}``.
    model
        ``"elo"`` or ``"melo"``.
    base_params
        Parameters held fixed across the grid.
    metric
        ``"log_loss"`` (default), ``"brier_score"`` or ``"accuracy"``.
    evaluation
        Slice/index selection of matches to score.  Defaults to all matches.
    keep_best_model
        Refit and keep the winning model on the result.

    Examples
    --------
    >>> from melo import grid_search
    >>> from melo.datasets import load_rps
    >>> result = grid_search(load_rps(), {"k": [1]}, model="melo", metric="log_loss")
    >>> len(result)
    1
    >>> result.best_score < 0.1
    True
    """
    kind = _normalise_model_type(model)
    table = data if isinstance(data, MatchTable) else parse_match_data(data)
    indices = _eval_indices(len(table), evaluation)
    base = dict(base_params or {})
    rows: list[dict[str, Any]] = []
    best_row = None
    for combo in _expand_grid(grid):
        params = {**base, **combo}
        fitted = fit_model(table, model=kind, **params)
        score, scores = _score_result(fitted.predictions[indices], fitted.outcomes[indices], metric)
        row = {**combo, **{k: values for k, values in params.items() if k not in combo}, **scores}
        rows.append(row)
        if best_row is None or (
            score > best_row[metric] if metric in _MAXIMISE else score < best_row[metric]
        ):
            best_row = row
    result = TuningResult(rows=rows, metric=metric, model=kind)
    if keep_best_model:
        result.best_model = fit_model(table, model=kind, **result.best_params)
    return result


@dataclass
class OptimizationResult:
    """Result of continuous hyperparameter optimisation."""

    params: dict[str, Any]
    score: float
    success: bool
    message: str
    nit: int = 0
    nfev: int = 0
    metric: str = "log_loss"
    raw_x: np.ndarray | None = None

    @property
    def best_params(self) -> dict[str, Any]:
        """Alias for :attr:`params`."""
        return self.params

    def __repr__(self) -> str:
        pretty = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v!r}" for k, v in self.params.items()
        )
        return f"OptimizationResult({self.metric}={self.score:.5f}, {pretty})"


def optimize_hyperparameters(
    data: Any,
    *,
    model: str = "melo",
    initial: Sequence[float],
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    method: str = "L-BFGS-B",
    param_names: Sequence[str] | None = None,
    evaluation: Any = None,
    metric: str = "log_loss",
    base_params: Mapping[str, Any] | None = None,
    seed: int = 1337,
    options: Mapping[str, Any] | None = None,
) -> OptimizationResult:
    """Optimise continuous hyperparameters with ``scipy.optimize.minimize``.

    By default Elo optimises ``(eta, player1_advantage)`` and mELO optimises
    ``(eta_1, eta_2, player1_advantage)``.  ``seed`` seeds the C matrix
    initialisation (mELO) so the objective is deterministic.
    """
    try:
        from scipy.optimize import minimize
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "optimize_hyperparameters needs scipy; install it with: pip install scipy"
        ) from exc

    kind = _normalise_model_type(model)
    table = data if isinstance(data, MatchTable) else parse_match_data(data)
    indices = _eval_indices(len(table), evaluation)
    names = (
        tuple(param_names)
        if param_names is not None
        else (DEFAULT_ELO_NAMES if kind == "elo" else DEFAULT_MELO_NAMES)
    )
    x0 = np.asarray(initial, dtype=np.float64)
    if x0.shape != (len(names),):
        raise ValueError(f"initial has {x0.size} values for {len(names)} parameters {names}")
    base = dict(base_params or {})

    def objective(x: np.ndarray) -> float:
        params = {**base, **{name: float(val) for name, val in zip(names, x)}}
        if kind == "melo":
            params.setdefault("seed", seed)
        fitted = fit_model(table, model=kind, **params)
        score, _ = _score_result(fitted.predictions[indices], fitted.outcomes[indices], metric)
        return -score if metric in _MAXIMISE else score

    result = minimize(
        objective,
        x0,
        method=method,
        bounds=bounds,
        options=dict(options or {"maxiter": 200}),
    )
    params = {**base, **{name: float(val) for name, val in zip(names, result.x)}}
    if kind == "melo":
        params.setdefault("seed", seed)
    score = -float(result.fun) if metric in _MAXIMISE else float(result.fun)
    return OptimizationResult(
        params=params,
        score=score,
        success=bool(result.success),
        message=str(result.message),
        nit=int(getattr(result, "nit", 0)),
        nfev=int(getattr(result, "nfev", 0)),
        metric=metric,
        raw_x=np.asarray(result.x, dtype=np.float64),
    )


def refit_best(
    data: Any,
    best_params: Mapping[str, Any],
    *,
    model: str = "melo",
) -> EloModel | MELOModel:
    """Fit a fresh model with a winning parameter dictionary."""
    params = {k: v for k, v in best_params.items() if k not in _METRIC_KEYS}
    return fit_model(data, model=model, **params)


def _per_match_loss(
    outcome: np.ndarray, prediction: np.ndarray, tol: float = DEFAULT_TOL
) -> np.ndarray:
    p = np.clip(prediction, tol, 1.0 - tol)
    return -(outcome * np.log(p) + (1.0 - outcome) * np.log(1.0 - p))


@dataclass
class BacktestResult:
    """Causal forecasts and losses from one model on an evaluation slice."""

    predictions: np.ndarray
    outcomes: np.ndarray
    model_name: str = "model"
    model: Any = field(default=None, repr=False)

    def __len__(self) -> int:
        return int(self.predictions.size)

    def metrics(self, *, tol: float = DEFAULT_TOL) -> dict[str, float]:
        """Log-loss, Brier score, accuracy and sample size."""
        return evaluate(self.outcomes, self.predictions, tol=tol)

    def losses(self, kind: str = "log_loss", *, tol: float = DEFAULT_TOL) -> np.ndarray:
        """Per-match losses, useful for paired comparisons."""
        if kind == "brier_score":
            return (self.outcomes - self.predictions) ** 2
        if kind == "log_loss":
            return _per_match_loss(self.outcomes, self.predictions, tol=tol)
        raise ValueError("kind must be 'log_loss' or 'brier_score'")

    def to_frame(self) -> Any:
        """Return the forecasts as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(
            {
                "outcome": self.outcomes,
                "prediction": self.predictions,
                "log_loss": self.losses("log_loss"),
                "brier_score": self.losses("brier_score"),
            }
        )

    def __repr__(self) -> str:
        scores = self.metrics()
        return (
            f"BacktestResult({self.model_name}, n={len(self)}, "
            f"log_loss={scores['log_loss']:.4f}, accuracy={scores['accuracy']:.3f})"
        )


def walk_forward(
    data: Any,
    *,
    model: str = "melo",
    evaluation: Any = None,
    keep_model: bool = True,
    **params: Any,
) -> BacktestResult:
    """Fit a causal online model and return its forecasts on a match slice.

    This is a thin convenience wrapper around :func:`fit_model`: the model
    predicts each match before updating, so scoring any slice of the fitted
    sequence is leak-free.
    """
    table = data if isinstance(data, MatchTable) else parse_match_data(data)
    fitted = fit_model(table, model=model, **params)
    indices = _eval_indices(len(table), evaluation)
    return BacktestResult(
        predictions=fitted.predictions[indices].copy(),
        outcomes=fitted.outcomes[indices].copy(),
        model_name=str(model),
        model=fitted if keep_model else None,
    )


@dataclass
class ModelComparison:
    """Metrics and paired loss series for several fitted models."""

    rows: list[dict[str, Any]]
    metric: str = "log_loss"
    baseline: str | None = None
    losses: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        reverse = self.metric in _MAXIMISE
        self.rows.sort(key=lambda row: row[self.metric], reverse=reverse)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def best(self) -> dict[str, Any]:
        """The best row according to :attr:`metric`."""
        return self.rows[0]

    @property
    def best_model_name(self) -> str:
        """Name of the best model."""
        return str(self.rows[0]["model"])

    def to_frame(self) -> Any:
        """Return the comparison as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(self.rows)

    def diebold_mariano(
        self, model_a: str, model_b: str, *, horizon: int = 1
    ) -> tuple[float, float]:
        """Paired Diebold-Mariano test between two models' log-loss series."""
        if model_a not in self.losses or model_b not in self.losses:
            raise KeyError(f"unknown model in comparison; available: {sorted(self.losses)}")
        return diebold_mariano(self.losses[model_a], self.losses[model_b], horizon=horizon)

    def __repr__(self) -> str:
        best = self.rows[0]
        return (
            f"ModelComparison({len(self.rows)} models, best={best['model']!r}, "
            f"{self.metric}={best[self.metric]:.4f})"
        )


def compare_models(
    models: Mapping[str, Any],
    *,
    evaluation: Any = None,
    metric: str = "log_loss",
    baseline: str | None = None,
) -> ModelComparison:
    """Compare already-fitted models on the same causal prediction window.

    Parameters
    ----------
    models
        Mapping from display name to fitted :class:`EloModel` or
        :class:`MELOModel`.  Models must have recorded the same number of
        matches (i.e. have been fitted on the same fixture list).
    evaluation
        Optional slice, ``(start, stop)`` pair, mask or index array applied to
        the recorded predictions/outcomes.
    metric
        Ranking metric: ``"log_loss"``, ``"brier_score"`` or ``"accuracy"``.
    baseline
        Optional model name; adds paired Diebold-Mariano statistics against
        it using per-match log-loss.
    """
    if not models:
        raise ValueError("models must not be empty")
    names = list(models)
    first = models[names[0]]
    n = int(first.predictions.size)
    for name, model in models.items():
        if int(model.predictions.size) != n:
            raise ValueError(
                f"model {name!r} has {model.predictions.size} predictions, expected {n}"
            )
        if not np.allclose(model.outcomes, first.outcomes):
            raise ValueError(f"model {name!r} was scored on different outcomes")
    if baseline is not None and baseline not in models:
        raise KeyError(f"baseline {baseline!r} is not in models")
    indices = _eval_indices(n, evaluation)
    rows: list[dict[str, Any]] = []
    losses: dict[str, np.ndarray] = {}
    for name in names:
        model = models[name]
        outcomes = model.outcomes[indices]
        predictions = model.predictions[indices]
        scores = evaluate(outcomes, predictions)
        rows.append({"model": name, **scores})
        losses[name] = _per_match_loss(outcomes, predictions)
    if baseline is not None:
        base_loss = losses[baseline]
        for row in rows:
            name = row["model"]
            if name == baseline:
                row["dm_stat_vs_baseline"] = 0.0
                row["dm_p_value_vs_baseline"] = 1.0
            else:
                stat, pvalue = diebold_mariano(losses[name], base_loss)
                row["dm_stat_vs_baseline"] = stat
                row["dm_p_value_vs_baseline"] = pvalue
    comparison = ModelComparison(rows=rows, metric=metric, baseline=baseline, losses=losses)
    if metric not in comparison.rows[0]:
        raise ValueError(f"unknown metric {metric!r}")
    return comparison
