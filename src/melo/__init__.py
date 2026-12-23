"""Multidimensional Elo (mELO) ratings in Python.

An implementation of the mELO rating system of

    Balduzzi, D., Tuyls, K., Perolat, J., & Graepel, T. (2018).
    *Re-evaluating Evaluation.* NeurIPS 2018. https://arxiv.org/abs/1806.02643

mELO extends Elo with a low-rank vector ``c_i`` per player so that cyclic,
non-transitive interactions (rock-paper-scissors and friends) can be modelled
and predicted.  The API follows openskill.py and the author's ``bscores``
package: stateful models with ``rate``, ``rate_result``, ``add_matches``,
``rating``, ``leaderboard``, ``predict_win`` and ``predict_rank``.

Quick start
-----------
>>> from melo import MELOModel
>>> from melo.datasets import load_rps
>>> rps = load_rps()
>>> model = MELOModel(k=1).fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index)
>>> [r.name for r in model.leaderboard()]
['PAPER', 'SCISSORS', 'ROCK']

Predictions from a fitted model:

>>> model.predict_win([["PAPER"], ["ROCK"]])[0] > 0.99
True
>>> model.prediction_matrix(["PAPER", "ROCK", "SCISSORS"], decimals=3)
array([[0.5  , 0.999, 0.001],
       [0.001, 0.5  , 0.999],
       [0.999, 0.001, 0.5  ]])

Where things live
-----------------
:mod:`melo.models`         ``EloModel``, ``MELOModel``, ``Rating``
:mod:`melo.api`            ``fit_elo`` and ``fit_melo`` helpers
:mod:`melo.omega`          ``omega_matrix`` and signed-area advantage
:mod:`melo.decomposition`  Hodge/Schur decomposition and C estimation
:mod:`melo.metrics`        log-loss, Brier, accuracy, Diebold-Mariano
:mod:`melo.datasets`       bundled RPS/RPSSL/RPSFW/AFL data
:mod:`melo.noise`          outcome noise and signal-to-noise helpers
:mod:`melo.tuning`         hyperparameter search and optimisation
:mod:`melo.diagnostics`    calibration and model summaries
:mod:`melo.simulation`     reproducible noise experiments
:mod:`melo.plotting`       matplotlib figures
:mod:`melo.nash`           max-entropy Nash averaging
"""

from __future__ import annotations

from .api import fit_elo, fit_melo
from .datasets import (
    AFLMatchData,
    load_afl,
    load_rps,
    load_rpsfw,
    load_rpssl,
    load_unordered_rps,
)
from .decomposition import (
    CEstimate,
    CInitialization,
    HodgeDecomposition,
    SchurDecomposition,
    curl,
    div,
    empirical_probability_matrix,
    estimate_advantage_matrix,
    estimate_c_from_data,
    estimate_c_matrix,
    grad,
    hodge_decomposition,
    orthogonality_diagnostics,
    required_k,
    rot,
    schur_decomposition,
)
from .diagnostics import (
    CalibrationCurve,
    calibration_curve,
    explain_prediction,
    head_to_head,
    model_summary,
    prediction_components,
    reliability_table,
)
from .metrics import (
    accuracy,
    brier_score,
    classification_error,
    diebold_mariano,
    evaluate,
    log_loss,
)
from .models import (
    ALPHA_ELO,
    EloModel,
    MELOModel,
    Rating,
    load_model,
    prediction_matrix,
    sigmoid,
)
from .nash import NashResult, maxent_nash, nash_averaging, redundancy_example
from .noise import flip_outcomes, signal_to_noise_ratio
from .omega import advantage_matrix, omega_apply, omega_matrix, signed_area
from .simulation import (
    NoiseCurveResult,
    brier_against_truth,
    brier_surface,
    noise_brier_curve,
    rpsfw_test_data,
    rpsfw_true_probabilities,
    simulate_rpsfw,
)
from .tuning import (
    BacktestResult,
    ModelComparison,
    OptimizationResult,
    TuningResult,
    compare_models,
    fit_model,
    grid_search,
    optimize_hyperparameters,
    refit_best,
    walk_forward,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "fit_elo",
    "fit_melo",
    "EloModel",
    "MELOModel",
    "Rating",
    "load_model",
    "prediction_matrix",
    "sigmoid",
    "ALPHA_ELO",
    "omega_matrix",
    "advantage_matrix",
    "omega_apply",
    "signed_area",
    "grad",
    "div",
    "rot",
    "curl",
    "hodge_decomposition",
    "schur_decomposition",
    "required_k",
    "estimate_c_matrix",
    "CEstimate",
    "CInitialization",
    "empirical_probability_matrix",
    "estimate_advantage_matrix",
    "estimate_c_from_data",
    "orthogonality_diagnostics",
    "HodgeDecomposition",
    "SchurDecomposition",
    "log_loss",
    "brier_score",
    "accuracy",
    "classification_error",
    "evaluate",
    "diebold_mariano",
    "load_afl",
    "load_rps",
    "load_rpssl",
    "load_rpsfw",
    "load_unordered_rps",
    "AFLMatchData",
    "flip_outcomes",
    "signal_to_noise_ratio",
    "simulate_rpsfw",
    "rpsfw_true_probabilities",
    "rpsfw_test_data",
    "brier_against_truth",
    "brier_surface",
    "noise_brier_curve",
    "NoiseCurveResult",
    "grid_search",
    "optimize_hyperparameters",
    "fit_model",
    "refit_best",
    "BacktestResult",
    "walk_forward",
    "ModelComparison",
    "compare_models",
    "TuningResult",
    "OptimizationResult",
    "calibration_curve",
    "reliability_table",
    "explain_prediction",
    "prediction_components",
    "model_summary",
    "head_to_head",
    "CalibrationCurve",
    "maxent_nash",
    "nash_averaging",
    "redundancy_example",
    "NashResult",
]
