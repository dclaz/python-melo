from __future__ import annotations

import numpy as np
import pytest

from melo import (
    brier_against_truth,
    brier_surface,
    noise_brier_curve,
    rpsfw_test_data,
    rpsfw_true_probabilities,
    signal_to_noise_ratio,
    simulate_rpsfw,
)
from melo.noise import flip_outcomes
from melo.tuning import fit_model


def test_flip_outcomes():
    assert flip_outcomes([0, 1, 0, 1], flip_probability=0.0, rng=1).tolist() == [
        0.0,
        1.0,
        0.0,
        1.0,
    ]
    assert flip_outcomes([0, 1, 0, 1], flip_probability=1.0, rng=1).tolist() == [
        1.0,
        0.0,
        1.0,
        0.0,
    ]
    rng = np.random.default_rng(0)
    noisy = flip_outcomes(np.ones(2000), flip_probability=0.25, rng=rng)
    assert 0.7 < noisy.mean() < 0.8
    draws = flip_outcomes(np.full(1000, 0.5), flip_probability=0.0, rng=0)
    assert set(np.unique(draws)) <= {0.0, 1.0}
    assert 0.45 < draws.mean() < 0.55
    with pytest.raises(ValueError):
        flip_outcomes([0.2], flip_probability=0.1)
    with pytest.raises(ValueError):
        flip_outcomes([0.0], flip_probability=1.5)
    assert flip_outcomes([], flip_probability=0.1).size == 0


def test_signal_to_noise_ratio():
    assert np.isinf(signal_to_noise_ratio(0.0))
    assert signal_to_noise_ratio(0.5) == 0.0
    assert signal_to_noise_ratio(0.1) == pytest.approx(0.4 / np.sqrt(0.09))
    with pytest.raises(ValueError):
        signal_to_noise_ratio(0.6)


def test_rpsfw_true_probability_matrix():
    P = rpsfw_true_probabilities(0.0)
    names = ["ROCK", "PAPER", "SCISSORS", "FIRE", "WATER"]
    idx = {n: i for i, n in enumerate(names)}
    assert np.allclose(P + P.T, 1.0)
    assert np.allclose(np.diag(P), 0.5)
    # cycle
    assert P[idx["PAPER"], idx["ROCK"]] == 1.0
    assert P[idx["SCISSORS"], idx["PAPER"]] == 1.0
    assert P[idx["ROCK"], idx["SCISSORS"]] == 1.0
    # fire/water
    assert P[idx["FIRE"], idx["ROCK"]] == 1.0
    assert P[idx["WATER"], idx["FIRE"]] == 1.0
    assert P[idx["FIRE"], idx["WATER"]] == 0.0
    P2 = rpsfw_true_probabilities(0.1)
    assert P2[idx["PAPER"], idx["ROCK"]] == pytest.approx(0.9)
    assert P2[idx["ROCK"], idx["PAPER"]] == pytest.approx(0.1)
    assert P2[idx["ROCK"], idx["ROCK"]] == 0.5
    with pytest.raises(ValueError):
        rpsfw_true_probabilities(0.6)


def test_simulate_rpsfw_and_test_data():
    df = simulate_rpsfw(200, 0.1, seed=4)
    assert len(df) == 200
    assert list(df.columns) == ["time_index", "throw_1", "throw_2", "outcome"]
    assert set(np.unique(df["outcome"])) <= {0.0, 0.5, 1.0}
    table = simulate_rpsfw(50, 0.0, seed=4, as_frame=False)
    assert table.outcome.size == 50
    test = rpsfw_test_data(0.2, as_frame=False)
    assert len(test) == 25
    assert np.allclose(test.outcome, rpsfw_true_probabilities(0.2).reshape(-1))
    assert test.outcome[0] == 0.5
    with pytest.raises(ValueError):
        simulate_rpsfw(0)


def test_brier_against_truth_and_surface():
    data = simulate_rpsfw(400, 0.0, seed=11, as_frame=False)
    test = rpsfw_test_data(0.0, as_frame=False)
    model = fit_model(data, model="melo", k=2, eta_1=27, eta_2=0.5, seed=0)
    score = brier_against_truth(model, test)
    assert 0.0 <= score <= 1.0
    surface = brier_surface(
        data,
        test,
        eta_1_values=[20.0, 27.0],
        eta_2_values=[0.1, 0.5],
        k=2,
        seed=0,
    )
    assert surface.shape == (2, 2)
    assert np.all(np.isfinite(surface))


def test_noise_brier_curve_shape():
    result = noise_brier_curve(
        [0.0, 0.2], [100, 200], k=2, eta_1=27, eta_2=0.5, replications=1, seed=1
    )
    assert result.brier.shape == (2, 2)
    frame = result.to_frame()
    assert len(frame) == 4
    assert set(frame.columns) == {"kappa", "n", "brier"}
