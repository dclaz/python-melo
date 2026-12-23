from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from melo import fit_melo, grid_search
from melo.datasets import load_rps, load_rpsfw
from melo.decomposition import grad
from melo.nash import redundancy_example
from melo.plotting import (
    plot_advantage_matrix,
    plot_c_vectors,
    plot_calibration,
    plot_dominance_graph,
    plot_melo_geometry,
    plot_noise_curve,
    plot_noise_surface,
    plot_prediction_matrix,
    plot_ratings,
    plot_schur_geometry,
    plot_tuning,
)
from melo.simulation import NoiseCurveResult, rpsfw_true_probabilities


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_ratings_and_c_and_adv_plots():
    model = fit_melo(load_rps(), k=1, save_history=True)
    ax = plot_ratings(model)
    assert ax.get_title().startswith("mELO ratings")
    axes = plot_c_vectors(model)
    assert axes.shape == (3,)
    ax_adv = plot_advantage_matrix(model)
    assert len(ax_adv.images) == 1
    mat = np.full((3, 3), 0.5)
    ax_pred = plot_prediction_matrix(mat, ["a", "b", "c"])
    assert len(ax_pred.images) == 1


def test_ratings_requires_history():
    model = fit_melo(load_rps(), k=1, save_history=False)
    with pytest.raises(ValueError):
        plot_ratings(model)
    with pytest.raises(ValueError):
        plot_c_vectors(model)
    with pytest.raises(TypeError):
        plot_advantage_matrix(None)


def test_dominance_graph():
    P = rpsfw_true_probabilities(0.0)
    names = ["ROCK", "PAPER", "SCISSORS", "FIRE", "WATER"]
    ax = plot_dominance_graph(names, P, title="RPSFW")
    assert ax.get_title() == "RPSFW"
    with pytest.raises(ValueError):
        plot_dominance_graph(["a", "b"], np.zeros((3, 3)))


def test_schur_and_melo_geometry():
    T = grad(np.array([3.0, 2.0, 1.0, 0.0]))
    C, _ = redundancy_example()
    axes = plot_schur_geometry(T, C)
    assert len(axes) == 2
    model = fit_melo(load_rpsfw(), k=2, save_history=True)
    ax = plot_melo_geometry(model.c_matrix, model.players)
    assert "geometry" in ax.get_title()
    with pytest.raises(ValueError):
        plot_melo_geometry(np.zeros((3, 1)))


def test_noise_plots_and_calibration_and_tuning():
    surface = np.linspace(0.1, 0.5, 9).reshape(3, 3)
    ax = plot_noise_surface(surface, [10, 20, 30], [0.1, 0.2, 0.3])
    assert len(ax.images) == 1
    with pytest.raises(ValueError):
        plot_noise_surface(np.zeros((2, 2)), [1, 2, 3], [1, 2])
    result = NoiseCurveResult(
        kappas=np.array([0.1, 0.2]),
        sizes=np.array([100, 200]),
        brier=np.array([[0.2, 0.15], [0.3, 0.25]]),
    )
    ax2 = plot_noise_curve(result)
    assert ax2.get_ylabel().startswith("Brier")
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200)
    y = (rng.uniform(size=200) < p).astype(float)
    ax3 = plot_calibration(y, p)
    assert ax3.get_title() == "Calibration"
    grid = grid_search(load_rps(), {"eta": [20.0, 27.0]}, model="elo")
    ax4 = plot_tuning(grid, key="eta")
    assert "eta" in ax4.get_xlabel()


def test_new_diagnostic_plots():
    from melo import compare_models, fit_elo, fit_melo
    from melo.plotting import plot_c_norms, plot_learning_curve, plot_model_comparison

    data = load_rps()
    model = fit_melo(data, k=1, save_history=True)
    ax = plot_c_norms(model)
    assert ax.get_title() == "C-matrix norm over time"
    ax2 = plot_learning_curve(model, window=10)
    assert "learning curve" in ax2.get_title()
    comparison = compare_models({"Elo": fit_elo(data), "mELO": model})
    ax3 = plot_model_comparison(comparison)
    assert "Model comparison" in ax3.get_title()
    curve = plot_calibration([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2], confidence_bands=True)
    assert curve.get_title() == "Calibration"
    from melo import MELOModel

    with pytest.raises(ValueError):
        plot_c_norms(MELOModel(k=1).fit(data=data))
