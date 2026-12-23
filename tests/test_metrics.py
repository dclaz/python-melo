from __future__ import annotations

import numpy as np
import pytest

from melo import metrics


def test_log_loss():
    p = [0.9, 0.1, 0.8, 0.5]
    y = [1, 0, 1, 0]
    expected = float(
        np.mean(-(np.array(y) * np.log(p) + (1 - np.array(y)) * np.log(1 - np.array(p))))
    )
    assert metrics.log_loss(y, p) == pytest.approx(expected)
    assert metrics.log_loss([0.5], [0.5]) == pytest.approx(np.log(2))


def test_log_loss_clipping():
    assert np.isfinite(metrics.log_loss([1.0], [0.0]))
    assert metrics.log_loss([1.0], [0.0], tol=0.01) == pytest.approx(-np.log(0.01))
    with pytest.raises(ValueError):
        metrics.log_loss([1.0], [0.5], tol=0.5)


def test_brier_accuracy_and_evaluate():
    y = [1, 0, 0.5, 1]
    p = [0.9, 0.2, 0.5, 0.4]
    assert metrics.brier_score(y, p) == pytest.approx(np.mean((np.array(y) - np.array(p)) ** 2))
    # draws and misclassifications: only rows 0 and 1 are correct
    assert metrics.accuracy(y, p) == pytest.approx(0.5)
    assert metrics.classification_error(y, p) == pytest.approx(0.5)
    report = metrics.evaluate(y, p)
    assert report["n"] == 4
    assert set(report) >= {"n", "log_loss", "brier_score", "accuracy", "classification_error"}


def test_metric_validation():
    with pytest.raises(ValueError):
        metrics.log_loss([1, 0], [0.5])
    with pytest.raises(ValueError):
        metrics.log_loss([], [])
    with pytest.raises(ValueError):
        metrics.brier_score([1, 0], [0.5])


def test_diebold_mariano():
    a = np.array([0.1, 0.2, 0.15, 0.3, 0.2])
    b = a + 0.1
    stat, p = metrics.diebold_mariano(a, b)
    assert stat < 0
    assert 0.0 <= p <= 1.0
    assert metrics.diebold_mariano(a, a) == (0.0, 1.0)
    with pytest.raises(ValueError):
        metrics.diebold_mariano([1.0], [2.0])
    with pytest.raises(ValueError):
        metrics.diebold_mariano(a, b, horizon=0)
