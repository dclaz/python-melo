from __future__ import annotations

import numpy as np
import pytest

from melo import (
    calibration_curve,
    explain_prediction,
    fit_elo,
    fit_melo,
    head_to_head,
    model_summary,
    reliability_table,
)
from melo.datasets import load_rps


def test_calibration_curve():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 1000)
    y = (rng.random(1000) < p).astype(float)
    curve = calibration_curve(y, p, bins=10)
    assert curve.mean_predicted.size == curve.observed.size == curve.counts.size
    assert np.all(curve.counts > 0)
    assert curve.to_frame().shape[0] == curve.counts.size
    quant = calibration_curve(y, p, bins=5, strategy="quantile")
    assert quant.mean_predicted.size <= 5
    with pytest.raises(ValueError):
        calibration_curve(y, p[:-1])
    with pytest.raises(ValueError):
        calibration_curve([1.0], [0.5], strategy="nope")
    with pytest.raises(ValueError):
        reliability_table([], [])


def test_calibration_curve_drops_empty_bins():
    y = [1, 0, 1, 0]
    p = [0.05, 0.06, 0.07, 0.08]
    curve = calibration_curve(y, p, bins=10)
    assert curve.counts.tolist() == [4]


def test_explain_prediction_components():
    elo = fit_elo(load_rps())
    explanation = explain_prediction(elo, "PAPER", "ROCK")
    assert explanation["interaction"] == 0.0
    assert explanation["logit"] == pytest.approx(
        np.log(10)
        / 400
        * (explanation["rating_1"] + explanation["player1_advantage"] - explanation["rating_2"])
    )
    melo = fit_melo(load_rps(), k=1)
    explanation2 = explain_prediction(melo, "PAPER", "ROCK")
    assert explanation2["interaction"] == pytest.approx(melo.advantage_for("PAPER", "ROCK"))
    assert 0.0 < explanation2["probability"] < 1.0


def test_model_summary():
    summary = model_summary(fit_elo(load_rps()))
    assert summary["type"] == "ELO"
    assert summary["players"] == 3
    assert summary["matches"] == 120
    assert summary["log_loss"] is not None
    summary2 = model_summary(fit_melo(load_rps(), k=1))
    assert summary2["type"] == "mELO"
    assert summary2["k"] == 1
    assert summary2["advantage_rms"] > 0


def test_head_to_head():
    record = head_to_head(load_rps(), "PAPER", "ROCK")
    assert record["games"] == 40
    assert record["a_wins"] == 40
    assert record["b_wins"] == 0
    assert record["a_win_rate"] == pytest.approx(1.0)
    reverse = head_to_head(load_rps(), "ROCK", "PAPER")
    assert reverse["a_wins"] == 0
    none = head_to_head(load_rps(), "PAPER", "PAPER")
    assert none["games"] == 0 and np.isnan(none["a_win_rate"])


def test_head_to_head_counts_draws_once():
    data = {
        "time_index": [1, 2, 3],
        "player_1": ["a", "b", "a"],
        "player_2": ["b", "a", "b"],
        "outcome": [0.5, 1.0, 1.0],
    }
    record = head_to_head(data, "a", "b")
    assert record["games"] == 3
    assert record["draws"] == 1
    assert record["a_wins"] == 1
    assert record["b_wins"] == 1


def test_prediction_components():
    from melo import MELOModel, prediction_components

    rps = load_rps()
    melo = MELOModel(k=1).fit(data=rps)
    comp = prediction_components(melo, ["PAPER", "ROCK"], ["ROCK", "PAPER"])
    assert np.allclose(
        comp["probability"], melo.predict_proba(["PAPER", "ROCK"], ["ROCK", "PAPER"])
    )
    assert comp["interaction"][0] == pytest.approx(melo.advantage_for("PAPER", "ROCK"))
    assert comp["interaction"][0] == pytest.approx(-comp["interaction"][1])
    assert 0.0 <= comp["variance_share_rating"] <= 1.0
    from melo import EloModel

    elo = EloModel().fit(data=rps)
    comp_elo = prediction_components(elo, ["PAPER", "ROCK"], ["ROCK", "PAPER"])
    assert np.all(comp_elo["interaction"] == 0.0)
    assert comp_elo["variance_share_rating"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        prediction_components(melo, ["PAPER", "ROCK"], ["ROCK"])
    with pytest.raises(ValueError):
        prediction_components(melo, [], [])
