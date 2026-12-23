from __future__ import annotations

import pytest

from melo import grid_search, optimize_hyperparameters, refit_best
from melo.datasets import load_rps, load_rpsfw
from melo.tuning import fit_model


def test_fit_model_validation():
    data = load_rps()
    assert fit_model(data, model="elo", eta=27).predictions.size == 120
    assert fit_model(data, model="melo", k=1).k == 1
    with pytest.raises(ValueError):
        fit_model(data, model="nope")
    with pytest.raises(TypeError):
        fit_model(data, model="elo", bogus=1)


def test_grid_search_elo():
    data = load_rps()
    result = grid_search(
        data,
        {"eta": [15.0, 27.0, 40.0]},
        model="elo",
        evaluation=(0, 60),
    )
    assert len(result) == 3
    assert result.rows[0]["log_loss"] <= result.rows[-1]["log_loss"]
    assert set(result.best_params) == {"eta"}
    assert result.best_model is not None
    sensitivity = result.sensitivity("eta")
    assert len(sensitivity) == 3
    with pytest.raises(KeyError):
        result.sensitivity("nope")


def test_grid_search_melo_and_top():
    data = load_rpsfw().head(150)
    result = grid_search(
        data,
        {"k": [1, 2], "eta_2": [0.05, 0.5]},
        model="melo",
        base_params={"eta_1": 27.0, "seed": 0},
        evaluation=(50, 150),
    )
    assert len(result) == 4
    assert len(result.top(2)) == 2
    assert "k" in result.best_params and "eta_2" in result.best_params
    assert result.to_frame().shape[0] == 4
    refit = refit_best(data, result.best_params, model="melo")
    assert refit.predictions.size == 150


def test_grid_search_accuracy_metric():
    data = load_rps()
    result = grid_search(data, {"eta": [25.0, 27.0]}, model="elo", metric="accuracy")
    assert result.rows[0]["accuracy"] >= result.rows[-1]["accuracy"]


def test_optimize_hyperparameters_elo():
    data = load_rps()
    result = optimize_hyperparameters(
        data,
        model="elo",
        initial=[27.0, 0.0],
        bounds=[(1.0, 100.0), (-50.0, 100.0)],
        method="L-BFGS-B",
        evaluation=(0, 120),
        options={"maxiter": 3},
    )
    assert set(result.params) == {"eta", "player1_advantage"}
    assert result.raw_x.shape == (2,)
    assert 1.0 <= result.params["eta"] <= 100.0
    assert "OptimizationResult" in repr(result)


def test_optimize_hyperparameters_melo_and_errors():
    data = load_rpsfw().head(80)
    result = optimize_hyperparameters(
        data,
        model="melo",
        initial=[27.0, 0.2, 0.0],
        bounds=[(1.0, 80.0), (0.01, 1.0), (-20.0, 20.0)],
        base_params={"k": 2, "seed": 0},
        method="L-BFGS-B",
        evaluation=(0, 80),
        options={"maxiter": 2},
    )
    assert set(result.params) == {"eta_1", "eta_2", "player1_advantage", "k", "seed"}
    with pytest.raises(ValueError):
        optimize_hyperparameters(data, model="melo", initial=[1.0])
    with pytest.raises(ValueError):
        optimize_hyperparameters(data, model="elo", initial=[1.0], metric="bogus")
