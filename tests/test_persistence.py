from __future__ import annotations

import json

import numpy as np
import pytest

from melo import EloModel, MELOModel, load_model
from melo.datasets import load_rps


def test_elo_save_load_roundtrip(tmp_path):
    rps = load_rps()
    model = EloModel(save_history=True).fit(data=rps)
    path = tmp_path / "elo.json"
    assert model.save(path) == path
    assert path.exists()
    loaded = load_model(path)
    assert isinstance(loaded, EloModel)
    assert loaded.players == model.players
    assert np.allclose(loaded._rating, model._rating)
    assert np.allclose(loaded.predictions, model.predictions)
    assert np.allclose(loaded.rating_history, model.rating_history)
    assert loaded.eta == model.eta


def test_melo_save_load_and_copy(tmp_path):
    rps = load_rps()
    model = MELOModel(k=1, eta_2=0.25, save_history=True, seed=42).fit(data=rps)
    model.rate_result("PAPER", "ROCK", at=999)
    copy = model.copy()
    assert isinstance(copy, MELOModel)
    assert np.allclose(copy._rating, model._rating)
    assert np.allclose(copy._c, model._c)
    copy.rate_result("ROCK", "PAPER", at=1000)
    assert not np.allclose(copy._rating, model._rating)

    path = tmp_path / "melo.json"
    model.save(path)
    payload = json.loads(path.read_text())
    assert payload["model_type"] == "MELOModel"
    loaded = load_model(path)
    assert np.allclose(loaded._c, model._c)
    assert np.allclose(loaded.c_matrix, model.c_matrix)
    assert np.allclose(loaded.rating_history, model.rating_history)
    assert np.allclose(loaded.c_history, model.c_history)
    assert loaded._rng.bit_generator.state == model._rng.bit_generator.state
    assert loaded.k == model.k and loaded.eta_2 == model.eta_2


def test_from_dict_and_invalid_payload():
    model = MELOModel(k=2, c_decay=0.01, max_c_norm=50.0).fit(data=load_rps())
    restored = MELOModel.from_dict(model.to_dict())
    assert restored.c_decay == 0.01 and restored.max_c_norm == 50.0
    assert restored.k == 2
    payload = model.to_dict()
    payload["model_type"] = "Nope"
    with pytest.raises(ValueError):
        MELOModel.from_dict(payload)
    with pytest.raises(ValueError):
        EloModel.from_dict(model.to_dict())
