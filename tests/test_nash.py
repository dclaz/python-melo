from __future__ import annotations

import numpy as np
import pytest

from melo import maxent_nash, nash_averaging, redundancy_example


def test_paper_rps_and_redundancy_examples():
    C, A = redundancy_example()
    rps = maxent_nash(C)
    assert np.allclose(rps.probability, [1 / 3, 1 / 3, 1 / 3])
    assert rps.regret < 1e-8
    assert np.allclose(rps.nash_average, 0, atol=1e-8)
    redundant = maxent_nash(A)
    assert np.allclose(redundant.probability, [1 / 3, 1 / 3, 1 / 6, 1 / 6], atol=1e-5)
    assert np.allclose(redundant.nash_average, 0, atol=1e-7)
    assert redundant.entropy > rps.entropy


def test_paper_continuity_example():
    C = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]], dtype=float)
    T = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=float)
    eps = 0.3
    p = maxent_nash(C + eps * T).probability
    expected = np.array([(1 + eps) / 3, (1 - 2 * eps) / 3, (1 + eps) / 3])
    assert np.allclose(p, expected, atol=1e-5)
    dominant = maxent_nash(C + 0.8 * T).probability
    assert np.allclose(dominant, [1, 0, 0], atol=1e-5)


def test_nash_result_helpers_and_validation():
    C, _ = redundancy_example()
    result = nash_averaging(C, players=["A", "B", "C"])
    assert result.support.tolist() == [0, 1, 2]
    assert result.as_dict()["A"] == pytest.approx(1 / 3)
    assert "NashResult" in repr(result)
    with pytest.raises(ValueError):
        maxent_nash(np.ones((3, 3)))
    with pytest.raises(ValueError):
        maxent_nash(np.zeros((2, 3)))
