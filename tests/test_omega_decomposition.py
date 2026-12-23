from __future__ import annotations

import numpy as np
import pytest

from melo import decomposition as dec
from melo import omega as om
from melo.datasets import load_rps, load_rpsfw


def test_omega_matrix():
    W = om.omega_matrix(3)
    assert W.shape == (6, 6)
    assert np.allclose(W, -W.T)
    for b in range(3):
        assert W[2 * b, 2 * b + 1] == 1
        assert W[2 * b + 1, 2 * b] == -1
    assert np.all(W[0, 2:] == 0)
    with pytest.raises(ValueError):
        om.omega_matrix(0)
    with pytest.raises(TypeError):
        om.omega_matrix(1.5)


def test_omega_apply_and_signed_area():
    v = np.array([1.0, 2.0, 3.0, 4.0])
    applied = om.omega_apply(v)
    assert np.allclose(applied, [2.0, -1.0, 4.0, -3.0])
    assert np.allclose(applied, v @ om.omega_matrix(2).T)
    W = np.random.default_rng(1).normal(size=(2, 4))
    for row in W:
        assert np.allclose(om.omega_apply(row), row @ om.omega_matrix(2).T)
    a = np.array([1.0, 2.0])
    b = np.array([3.0, 5.0])
    assert om.signed_area(a, b) == pytest.approx(1 * 5 - 2 * 3)
    assert om.signed_area(a, a) == 0
    assert om.signed_area(a, b) == -om.signed_area(b, a)


def test_advantage_matrix():
    rng = np.random.default_rng(2)
    C = rng.normal(size=(5, 4))
    A = om.advantage_matrix(C, k=2)
    assert np.allclose(A, -A.T)
    assert np.allclose(np.diag(A), 0)
    assert np.allclose(A, C @ om.omega_matrix(2) @ C.T)
    with pytest.raises(ValueError):
        om.advantage_matrix(C, k=1)


def test_grad_div_rot_curl_and_hodge():
    r = np.array([3.0, 1.0, -1.0, -3.0])
    G = dec.grad(r)
    assert np.allclose(G, -G.T)
    assert np.allclose(dec.div(G), r)
    rng = np.random.default_rng(3)
    R = rng.normal(size=(4, 4))
    A = 0.5 * (R - R.T)
    h = dec.hodge_decomposition(A)
    assert np.allclose(h.transitive + h.cyclic, A)
    assert np.allclose(dec.div(h.cyclic), 0, atol=1e-12)
    assert np.allclose(dec.rot(h.transitive), 0, atol=1e-12)
    assert np.allclose(dec.rot(A), h.cyclic)
    c = dec.curl(A)
    assert c.shape == (4, 4, 4)
    assert np.allclose(c[0, 1, 2], A[0, 1] + A[1, 2] - A[0, 2])
    with pytest.raises(ValueError):
        dec.hodge_decomposition(np.ones((3, 3)))


def test_schur_decomposition_reconstructs_and_blocks():
    rng = np.random.default_rng(4)
    for k in (1, 2):
        C = rng.normal(size=(6, 2 * k))
        A = om.advantage_matrix(C)
        s = dec.schur_decomposition(A)
        assert np.allclose(s.reconstruct(), A, atol=1e-10)
        assert s.lambdas.size == k
        assert np.all(np.diff(s.lambdas) <= 1e-10)
        assert np.allclose(s.q.T @ s.q, np.eye(2 * k), atol=1e-10)
        assert np.allclose(s.lambda_matrix, -s.lambda_matrix.T)
        assert dec.required_k(A) == k
    zero = np.zeros((4, 4))
    s = dec.schur_decomposition(zero)
    assert s.rank == 0 and s.q.shape == (4, 0)
    with pytest.raises(ValueError):
        dec.schur_decomposition(np.eye(3))


def test_estimate_c_matrix_exact_and_truncated():
    rng = np.random.default_rng(5)
    C_true = rng.normal(size=(7, 4))
    A = om.advantage_matrix(C_true, k=2)
    exact = dec.estimate_c_matrix(A, k=2)
    assert exact.required_k == 2
    assert exact.error < 1e-20
    assert np.allclose(exact.reconstruction, A, atol=1e-10)
    truncated = dec.estimate_c_matrix(A, k=1)
    assert truncated.required_k == 2
    assert truncated.error > 0
    # Truncation is the best rank-2 antisymmetric approximation: residual
    # contains only the discarded Schur block.
    residual = A - truncated.reconstruction
    assert dec.required_k(residual) == 1
    assert np.allclose(truncated.c_matrix[:, 2:], 0)


def test_estimate_advantage_matrix_rps_and_rpsfw():
    A = dec.estimate_advantage_matrix(load_rps())
    assert A.shape == (3, 3)
    assert np.allclose(A, -A.T)
    assert np.allclose(np.diag(A), 0)
    assert A[0, 1] == pytest.approx(1000.0)
    assert A[1, 0] == pytest.approx(-1000.0)
    assert dec.required_k(A) == 1

    P, games, names = dec.empirical_probability_matrix(load_rpsfw())
    assert names == ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]
    assert np.allclose(P + P.T, 1.0)
    A2 = dec.estimate_advantage_matrix(load_rpsfw())
    assert dec.required_k(A2) == 2
    result = dec.estimate_c_matrix(A2, k=2)
    assert result.error < 1e-12


def test_estimate_c_from_data_and_warm_start():
    rps_init = dec.estimate_c_from_data(load_rps(), k=1)
    assert rps_init.players == ["PAPER", "ROCK", "SCISSORS"]
    assert rps_init.required_k == 1
    assert rps_init.c_matrix.shape == (3, 2)
    assert rps_init.error < 1e-12
    assert np.allclose(rps_init.ratings, 0.0, atol=1e-9)
    assert set(rps_init.rating_map()) == set(rps_init.players)
    assert set(rps_init.c_by_player()) == set(rps_init.players)
    assert len(rps_init.to_records()) == 3
    assert len(rps_init.to_ratings()) == 3

    rpsfw_init = dec.estimate_c_from_data(load_rpsfw(), k=2)
    assert rpsfw_init.required_k == 2
    assert rpsfw_init.c_matrix.shape == (5, 4)
    assert rpsfw_init.error < 1e-12
    report = dec.orthogonality_diagnostics(rpsfw_init.c_matrix, rpsfw_init.ratings)
    assert report["column_offdiag_max"] < 1e-10
    assert report["constant_overlap_max"] < 1e-10
    assert report["rating_overlap_max"] > 0.7
    with pytest.raises(ValueError):
        dec.orthogonality_diagnostics(rpsfw_init.c_matrix, rpsfw_init.ratings[:-1])


def test_smoothing_and_warm_start_model():
    from melo import fit_melo

    raw = dec.estimate_c_from_data(load_rpsfw(), k=2)
    smooth = dec.estimate_c_from_data(load_rpsfw(), k=2, smoothing=1.0)
    assert np.max(np.abs(smooth.ratings)) < np.max(np.abs(raw.ratings))
    assert dec.required_k(smooth.c_matrix @ dec.omega_matrix(2) @ smooth.c_matrix.T) == 2
    with pytest.raises(ValueError):
        dec.empirical_probability_matrix(load_rps(), smoothing=-1.0)

    rps_init = dec.estimate_c_from_data(load_rps(), k=1)
    warmed = fit_melo(
        load_rps(), k=1, initial_c_matrix=rps_init.c_matrix, initial_ratings=rps_init.to_records()
    )
    plain = fit_melo(load_rps(), k=1)
    assert warmed.log_loss < plain.log_loss
