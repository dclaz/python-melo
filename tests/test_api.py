from __future__ import annotations

import numpy as np
import pytest

from melo import (
    EloModel,
    MELOModel,
    fit_elo,
    fit_melo,
    prediction_matrix,
)
from melo.datasets import load_rps, load_rpsfw


def test_functional_api():
    rps = load_rps()
    elo = fit_elo(rps)
    melo = fit_melo(rps, k=1)
    assert isinstance(elo, EloModel)
    assert isinstance(melo, MELOModel)
    assert elo.predictions.shape == (120,)
    assert melo.predictions.shape == (120,)
    assert elo.outcomes.shape == (120,)
    assert elo.rating_history.shape == (3, 120, 3)
    assert melo.c_history.shape == (3, 120, 2)
    assert melo.rating_history.shape == (3, 120, 3)
    assert elo.c_matrix is None
    assert melo.k == 1 and melo.eta_1 == 16 and melo.eta_2 == 1
    assert elo.eta == 16


def test_functional_init_c_and_k_inference():
    rps = load_rps()
    base = fit_melo(rps, k=1)
    warm = fit_melo(rps, initial_c_matrix=base.c_matrix)
    assert warm.k == 1
    assert warm.c_matrix.shape == (3, 2)
    with pytest.raises(ValueError):
        fit_melo(rps, k=2, initial_c_matrix=base.c_matrix)


def test_predict_arguments_and_min_games():
    model = fit_melo(load_rps(), k=1)
    head = load_rps().head(4)
    predictions = model.predict_proba(head.throw_1, head.throw_2)
    assert predictions.shape == (4,)
    assert np.all((predictions > 0) & (predictions < 1))
    cold = fit_melo(load_rps().head(2), k=1)
    assert np.all(np.isnan(cold.predict_proba(head.throw_1, head.throw_2, min_games=15)))
    out = cold.predict_proba(head.throw_1, head.throw_2, min_games=15, default_ratings=2200.0)
    assert np.all(np.isfinite(out))


def test_prediction_matrix_options():
    model = fit_melo(load_rps(), k=1)
    matrix = prediction_matrix(model, ["PAPER", "ROCK", "SCISSORS", "PAPER"], decimals=2)
    assert matrix.shape == (3, 3)
    assert np.allclose(np.diag(matrix), 0.5)
    assert np.allclose(matrix + matrix.T, 1.0, atol=0.01)
    frame = prediction_matrix(model, ["PAPER", "ROCK", "SCISSORS"], as_frame=True)
    assert list(frame.index) == ["PAPER", "ROCK", "SCISSORS"]
    with pytest.raises(ValueError):
        prediction_matrix(model, [])


def test_advantage_matrix_options():
    model = fit_melo(load_rpsfw(), k=2)
    A = model.advantage_submatrix(["FIRE", "WATER"])
    assert A.shape == (2, 2)
    assert A[0, 1] < 0
    with pytest.raises(AttributeError):
        _ = fit_elo(load_rps()).advantage_matrix


def test_repr_and_to_frame():
    model = fit_melo(load_rps(), k=1)
    text = repr(model)
    assert text.startswith("MELOModel(")
    assert "matches=120" in text
    frame = model.to_frame()
    assert list(frame.columns[:7]) == [
        "player",
        "rating",
        "matches",
        "wins",
        "draws",
        "losses",
        "lag",
    ]
    assert len(frame) == 3
    sorted_frame = model.to_frame(sort=False)
    assert sorted_frame["player"].tolist() == sorted(model.players)


def test_rating_aliases_and_ordinal():
    model = fit_elo(load_rps())
    rating = model.leaderboard()[0]
    assert rating.score == rating.rating == rating.mu
    assert rating.ordinal(scale=0.5, target=100) == rating.rating * 0.5 + 100
    assert "rank=" in repr(rating)
