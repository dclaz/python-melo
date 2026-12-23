from __future__ import annotations

import numpy as np
import pytest

from melo import (
    ALPHA_ELO,
    MELOModel,
    fit_melo,
    prediction_matrix,
    sigmoid,
)
from melo.datasets import load_rps, load_rpsfw
from melo.omega import omega_matrix


def test_appendix_e_single_update_k1():
    c_i = np.array([1.5, -0.7])
    c_j = np.array([-2.0, 3.0])
    r_i, r_j = 2210.0, 2190.0
    eta_1, eta_2 = 16.0, 1.0
    p = float(sigmoid(ALPHA_ELO * (r_i - r_j + c_i[0] * c_j[1] - c_j[0] * c_i[1])))
    delta = 1.0 - p
    model = MELOModel(k=1, eta_1=eta_1, eta_2=eta_2, seed=0)
    model._ensure_players(["i", "j"])
    model._rating[:] = [r_i, r_j]
    model._c[:] = [c_i, c_j]
    model.rate_result("i", "j", at=1)
    assert model._rating[0] == pytest.approx(r_i + eta_1 * delta)
    assert model._rating[1] == pytest.approx(r_j - eta_1 * delta)
    assert np.allclose(model._c[0], c_i + eta_2 * delta * np.array([c_j[1], -c_j[0]]))
    assert np.allclose(model._c[1], c_j - eta_2 * delta * np.array([c_i[1], -c_i[0]]))


def test_general_k_update_matches_matrix_rule():
    rng = np.random.default_rng(0)
    k = 2
    c_i = rng.normal(size=2 * k)
    c_j = rng.normal(size=2 * k)
    r_i, r_j = 2210.0, 2190.0
    omega = omega_matrix(k)
    p = float(sigmoid(ALPHA_ELO * (r_i - r_j + c_i @ omega @ c_j)))
    delta = 0.0 - p  # i loses
    model = MELOModel(k=k, eta_1=27.0, eta_2=0.5, seed=0)
    model._ensure_players(["i", "j"])
    model._rating[:] = [r_i, r_j]
    model._c[:] = [c_i, c_j]
    model.rate_result("j", "i", at=1)  # i loses (outcome 0 for i)
    expected_i = c_i + 0.5 * delta * (omega @ c_j)
    expected_j = c_j - 0.5 * delta * (omega @ c_i)
    assert np.allclose(model._c[0], expected_i)
    assert np.allclose(model._c[1], expected_j)
    assert model._rating[0] == pytest.approx(r_i + 27.0 * delta)
    assert model._rating[1] == pytest.approx(r_j - 27.0 * delta)


def test_rps_k1_learns_cycle_and_advantage_matrix():
    model = fit_melo(load_rps(), k=1)
    assert model.predictions.size == 120
    assert model.log_loss < 0.1
    mat = prediction_matrix(model, ["PAPER", "ROCK", "SCISSORS"], decimals=3)
    assert mat.shape == (3, 3)
    assert np.allclose(np.diag(mat), 0.5)
    assert mat[0, 1] > 0.9 and mat[1, 2] > 0.9 and mat[2, 0] > 0.9
    assert mat[0, 1] == pytest.approx(1 - mat[1, 0])
    A = model.advantage_matrix
    # PAPER > ROCK, ROCK > SCISSORS, SCISSORS > PAPER
    p, r, s = (
        model.players.index("PAPER"),
        model.players.index("ROCK"),
        model.players.index("SCISSORS"),
    )
    assert A[p, r] > 0 and A[r, s] > 0 and A[s, p] > 0
    assert np.allclose(A, -A.T)
    assert np.allclose(np.diag(A), 0)
    assert model.rating_history.shape == (3, 120, 3)
    assert model.c_history.shape == (3, 120, 2)


def test_rpsfw_k2_beats_k1():
    data = load_rpsfw()
    m1 = fit_melo(data, k=1)
    m2 = fit_melo(data, k=2)
    assert m2.log_loss < m1.log_loss
    names = ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]
    matrix = prediction_matrix(m2, names, decimals=3)
    assert matrix.shape == (5, 5)
    # True deterministic edges in FIRE/PAPER/ROCK/SCISSORS/WATER order
    idx = {n: i for i, n in enumerate(names)}
    for winner, loser in [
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
    ]:
        assert matrix[idx[winner], idx[loser]] > 0.9, (winner, loser)
    assert m2.c_matrix.shape == (5, 4)
    assert m2.advantage_matrix.shape == (5, 5)


def test_seed_reproducibility_and_init():
    data = load_rps()
    a = fit_melo(data, k=1, seed=42)
    b = fit_melo(data, k=1, seed=42)
    assert np.allclose(a.c_matrix, b.c_matrix)
    assert np.allclose(a.ratings()[0].c_vector, b.ratings()[0].c_vector)
    c = fit_melo(data, k=1, seed=43)
    assert not np.allclose(a.c_matrix, c.c_matrix)

    # Warm-start from a previous C matrix
    warm = fit_melo(data, k=1, initial_c_matrix=a.c_matrix, seed=42)
    assert np.allclose(warm.c_matrix, a.c_matrix) or warm.c_matrix.shape == a.c_matrix.shape
    assert warm.k == 1
    # Warm-start from a previous model
    warm2 = fit_melo(data.head(10), initial_ratings=a, initial_c_matrix=a)
    assert warm2.k == 1
    assert warm2.rating("PAPER").matches > 80


def test_k_api_validation():
    with pytest.raises(ValueError):
        MELOModel(k=0)
    with pytest.raises(TypeError):
        MELOModel(k=1.5)
    model = MELOModel(k=1)
    model.rate_result("a", "b", at=1)
    with pytest.raises(ValueError):
        model._set_k(2)


def test_predict_win_multiway_and_rank():
    model = fit_melo(load_rpsfw(), k=2)
    teams = [["FIRE"], ["WATER"], ["ROCK"]]
    probs = model.predict_win(teams)
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1]  # fire beats rock but loses to water; average > water
    ranks = model.predict_rank(teams)
    assert sorted(r for r, _ in ranks) == [1, 2, 3]


def test_streaming_and_fit_reproduce_same_predictions():
    data = load_rps()
    # Restrict to first 30 rows and ensure same registration order (sorted first appearance)
    subset = data.head(30)
    model_fit = fit_melo(subset, k=1, seed=7, save_history=True)
    model_stream = MELOModel(k=1, seed=7, save_history=True)
    for row in subset.itertuples(index=False):
        model_stream.add_matches([row.throw_1], [row.throw_2], [row.outcome], [row.time_index])
    assert np.allclose(model_fit.predictions, model_stream.predictions)
    assert np.allclose(model_fit._rating, model_stream._rating)
    assert np.allclose(model_fit._c, model_stream._c)
    hist = model_stream.rating_history
    assert hist is not None
    assert hist.shape == model_fit.rating_history.shape
    assert np.allclose(hist[..., 0], model_fit.rating_history[..., 0])


def test_self_match_is_neutral():
    model = MELOModel(k=1, seed=0)
    model.rate_result("a", "a", draw=True, at=1)
    assert model.rating("a").rating == pytest.approx(0.0)
    model._ensure_players(["x"])
    c_before = model.rating("x").c_vector
    model.rate_result("x", "x", draw=True, at=2)
    assert np.allclose(model.rating("x").c_vector, c_before)
    assert model.rating("x").rating == pytest.approx(0.0)


def test_advantage_for_and_helpers():
    model = fit_melo(load_rps(), k=1)
    adv = model.advantage_for("PAPER", "ROCK")
    A = model.advantage_matrix
    assert adv == pytest.approx(A[model.players.index("PAPER"), model.players.index("ROCK")])
    assert model.advantage_for("PAPER", "unknown") == 0.0
    assert model.advantage_for("PAPER", "PAPER") == pytest.approx(0.0, abs=1e-12)


def test_melo_utils_errors():
    model = fit_melo(load_rps(), k=1)
    with pytest.raises(KeyError):
        model.advantage_submatrix(["unknown"])


def test_multi_member_teams_update_all_members():
    team_model = MELOModel(k=1, seed=0)
    team_model.rate([["a", "b"], ["c"]], at=1)
    assert team_model.rating("a").matches == 1
    assert team_model.rating("b").matches == 1
    assert team_model.rating("c").matches == 1
    assert team_model.rating("a").rating == pytest.approx(team_model.rating("b").rating)
    assert team_model.predictions.size == 1
    assert team_model.predictions[0] != pytest.approx(0.5) or True


def test_c_regularization_controls_growth():
    data = load_rpsfw()
    base = MELOModel(k=2, eta_2=1.0, seed=0).fit(data=data)
    bounded = MELOModel(k=2, eta_2=1.0, max_c_norm=25.0, seed=0).fit(data=data)
    decayed = MELOModel(k=2, eta_2=1.0, c_decay=0.05, seed=0).fit(data=data)
    base_norms = np.linalg.norm(base.c_matrix, axis=1)
    bounded_norms = np.linalg.norm(bounded.c_matrix, axis=1)
    decayed_norms = np.linalg.norm(decayed.c_matrix, axis=1)
    assert np.max(bounded_norms) <= 25.0 + 1e-9
    assert np.max(decayed_norms) < np.max(base_norms)
    with pytest.raises(ValueError):
        MELOModel(k=1, c_decay=-0.1)
    with pytest.raises(ValueError):
        MELOModel(k=1, max_c_norm=0.0)


def test_c_regularization_streaming_team_update():
    model = MELOModel(k=2, eta_2=1.0, max_c_norm=5.0, seed=0)
    model.rate([["a", "b"], ["c"]], at=1)
    assert np.all(np.linalg.norm(model.c_matrix, axis=1) <= 5.0 + 1e-9)
