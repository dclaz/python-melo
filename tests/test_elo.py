from __future__ import annotations

import numpy as np
import pytest

from melo import ALPHA_ELO, EloModel, fit_elo, sigmoid
from melo.datasets import load_rps


def test_single_match_hand_calculation():
    model = EloModel()
    ratings = model.rate(["a", "b"], at=1)
    r = ratings[0][0]
    b = ratings[1][0]
    assert r.rating == pytest.approx(8.0)
    assert b.rating == pytest.approx(-8.0)
    assert model.rating("a").matches == 1
    assert model.rating("a").wins == 1
    assert model.rating("b").losses == 1
    assert model.predictions[0] == pytest.approx(0.5)
    assert model.log_loss == pytest.approx(np.log(2))


def test_draw_and_advantage():
    model = EloModel()
    model.rate_result("a", "b", draw=True, at=1)
    assert model.rating("a").rating == pytest.approx(0.0)
    assert model.rating("a").draws == 1
    assert model.rating("b").draws == 1
    model2 = EloModel(eta=0.0, player1_advantage=100.0)
    model2.fit({"time_index": [1], "player_1": ["x"], "player_2": ["y"], "outcome": [1.0]})
    assert model2.predictions[0] == pytest.approx(sigmoid(ALPHA_ELO * 100))
    assert model2.rating("x").rating == 0.0  # eta=0


def test_rps_stays_near_zero_and_unpredictive():
    model = fit_elo(load_rps())
    table = model.to_frame()
    assert list(table.columns[:7]) == [
        "player",
        "rating",
        "matches",
        "wins",
        "draws",
        "losses",
        "lag",
    ]
    lookup = dict(zip(table["player"], table["rating"]))
    assert lookup["SCISSORS"] == pytest.approx(2.6, abs=0.1)
    assert lookup["ROCK"] == pytest.approx(2.6, abs=0.1)
    assert lookup["PAPER"] == pytest.approx(-5.1, abs=0.1)
    assert model.predictions.size == 120
    assert model.log_loss > 0.69
    # Elo cannot predict rock-paper-scissors: all probabilities are near 0.5
    assert np.allclose(model.predictions[:6], 0.5, atol=0.05)


def test_predictions_are_online_and_causal():
    model = EloModel()
    # Same timestamp: second match sees the first match's update (online paper rule).
    model.add_matches(["a", "b"], ["b", "c"], [1.0, 1.0], [1, 1])
    p_a_b = sigmoid(ALPHA_ELO * (0.0 - 0.0))
    r_b = 0.0 - 16 * (1 - p_a_b)
    p_b_c = sigmoid(ALPHA_ELO * (r_b - 0.0))
    assert model.predictions[0] == pytest.approx(p_a_b)
    assert model.predictions[1] == pytest.approx(p_b_c)
    assert model.predictions[1] < 0.5


def test_fit_parallel_and_unsorted_preserves_input_alignment():
    home = ["b", "a", "a"]
    away = ["a", "b", "b"]
    outcome = np.array([0.0, 1.0, 0.5])
    times = np.array([2, 1, 3])
    model = EloModel(save_history=True)
    model.fit(home, away, outcome, times)
    assert model.predictions.shape == (3,)
    # prediction for row 0 (time 2) must use match at time 1 already played
    assert model.predictions[0] != pytest.approx(0.5)
    assert model.periods.tolist() == [1.0, 2.0, 3.0]
    assert model.rating("a").matches == 3
    assert model.rating("b").matches == 3


def test_history_shape_channels_and_lag():
    model = EloModel(save_history=True)
    model.add_matches(["a", "b", "c"], ["b", "c", "a"], [1.0, 0.0, 1.0], [1, 2, 3])
    hist = model.rating_history
    assert hist.shape == (3, 3, 3)
    assert model.periods.tolist() == [1.0, 2.0, 3.0]
    a, c = model.players.index("a"), model.players.index("c")
    # a played at periods 1 and 3 -> lag 0 at end; c played at 2 and 3 -> lag 0
    assert hist[a, -1, 2] == 0
    assert hist[c, -1, 2] == 0
    # b played periods 1 and 2 only -> lag 1
    b = model.players.index("b")
    assert hist[b, -1, 2] == 1
    assert hist[a, -1, 1] == 2  # a's games


def test_lag_never_played_is_zero():
    model = EloModel()
    model.add_matches(["a"], ["b"], [1.0], [1])
    model._ensure_player("z")
    assert model.rating("z").lag == 0
    assert model.rating("a").lag == 0
    model.rate_result("a", "b", at=2)
    assert model.rating("a").lag == 0


def test_initial_ratings_continue_from_previous_model():
    first = EloModel()
    first.fit([["a", "b", 1.0]], home=None) if False else None
    first.add_matches(["a"], ["b"], [1.0], [1])
    second = EloModel()
    second.fit(
        {"time_index": [2], "player_1": ["b"], "player_2": ["c"], "outcome": [1.0]},
        initial_ratings=first,
    )
    assert second.rating("a").matches == 1
    assert second.rating("a").lag == 1
    assert second.rating("b").matches == 2
    assert second.rating("c").matches == 1
    assert second.predictions.size == 1


def test_predict_helpers_and_min_games():
    model = fit_elo(load_rps())
    head = load_rps().head(6)
    predictions = model.predict_proba(head.throw_1, head.throw_2)
    assert predictions.shape == (6,)
    assert np.all((predictions > 0) & (predictions < 1))
    # With min_games above the number of games, sides are unrated -> NaN
    cold = EloModel()
    cold.rate_result("a", "b", at=1)
    out = cold.predict_proba(home=["a"], away=["b"], min_games=15)
    assert np.isnan(out[0])
    out_default = cold.predict_proba(home=["a"], away=["b"], min_games=15, default_ratings=2200.0)
    assert out_default[0] == pytest.approx(0.5)
    thresholded = cold.predict_proba(["a"], ["b"], threshold=0.5)
    assert thresholded.tolist() == [1.0]


def test_predict_win_rank_and_leaderboard():
    model = fit_elo(load_rps())
    probs = model.predict_win([["PAPER"], ["ROCK"]])
    assert sum(probs) == pytest.approx(1.0)
    assert abs(probs[0] - probs[1]) < 0.08  # cycle => close to 0.5
    three = model.predict_win([["PAPER"], ["ROCK"], ["SCISSORS"]])
    assert sum(three) == pytest.approx(1.0)
    ranks = model.predict_rank([["PAPER"], ["ROCK"], ["SCISSORS"]])
    assert sorted(r for r, _ in ranks) == [1, 2, 3]
    board = model.leaderboard()
    assert [r.rating for r in board] == sorted((r.rating for r in board), reverse=True)
    assert sorted(r.rank for r in model.ratings()) == [1, 2, 3]
    assert [r.name for r in model.leaderboard()] == [
        r.name for r in sorted(model.ratings(), key=lambda r: (-r.rating, r.name))
    ]


def test_ratings_and_unknown_players():
    model = EloModel()
    model.rate_result("a", "b", at=1)
    with pytest.raises(KeyError):
        model.rating("nobody", default=False)
    assert model.rating("nobody").rating == 0.0
    assert "a" in model and "nobody" not in model
    assert len(model) == 2


def test_model_repr_and_to_frame():
    model = fit_elo(load_rps(), save_history=False)
    text = repr(model)
    assert text.startswith("EloModel(")
    assert "matches=120" in text
    frame = model.to_frame(sort=False)
    assert len(frame) == 3
    assert "player" in frame.columns
    assert model.log_loss is not None
