"""Benchmark the mELO engine.

Run from the repository root:

    python benchmarks/benchmark.py

Reports per-match costs for the Elo and mELO update loops on the bundled AFL
archive and on a synthetic 50-player, ~100k-match stream.
"""

from __future__ import annotations

import time

import numpy as np

from melo import EloModel, MELOModel, fit_elo, fit_melo
from melo.datasets import load_afl


def timed(fn, repeats: int = 5) -> float:
    fn()  # warm-up
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


def synthetic_stream(n: int = 100_000, players: int = 50, seed: int = 0):
    rng = np.random.default_rng(seed)
    p1 = rng.integers(0, players, n)
    p2 = rng.integers(0, players, n)
    keep = p1 != p2
    p1, p2 = p1[keep], p2[keep]
    n = p1.size
    skill = np.linspace(0.5, -0.5, players)
    prob = 1.0 / (1.0 + np.exp(-(skill[p1] - skill[p2])))
    outcome = (rng.random(n) < prob).astype(np.float64)
    times = np.arange(n, dtype=np.float64)
    return p1, p2, outcome, times


def main() -> None:
    afl = load_afl(as_frame=False)
    n_afl = len(afl)
    jobs = [
        (f"Elo, AFL {n_afl:,} (no history)", lambda: fit_elo(afl, save_history=False)),
        (f"Elo, AFL {n_afl:,} (history)", lambda: fit_elo(afl, save_history=True)),
        (
            f"mELO k=1, AFL {n_afl:,} (no history)",
            lambda: fit_melo(afl, k=1, save_history=False, seed=0),
        ),
        (
            f"mELO k=1, AFL {n_afl:,} (history)",
            lambda: fit_melo(afl, k=1, save_history=True, seed=0),
        ),
        (
            f"mELO k=2, AFL {n_afl:,} (no history)",
            lambda: fit_melo(afl, k=2, save_history=False, seed=0),
        ),
        (
            f"mELO k=2, AFL {n_afl:,} (history)",
            lambda: fit_melo(afl, k=2, save_history=True, seed=0),
        ),
    ]
    print(f"{'workload':44s} {'ms/run':>9s} {'us/match':>10s}")
    for label, fn in jobs:
        seconds = timed(fn)
        print(f"{label:44s} {seconds * 1000:9.2f} {seconds / len(afl) * 1e6:10.2f}")

    p1, p2, outcome, times = synthetic_stream()
    n = p1.size
    print(f"\nSynthetic stream: {n:,} matches, 50 players")
    for label, fn in [
        ("Elo stream", lambda: EloModel().fit(home=p1, away=p2, outcome=outcome, times=times)),
        (
            "mELO k=1 stream",
            lambda: MELOModel(k=1, seed=0).fit(home=p1, away=p2, outcome=outcome, times=times),
        ),
        (
            "mELO k=2 stream",
            lambda: MELOModel(k=2, seed=0).fit(home=p1, away=p2, outcome=outcome, times=times),
        ),
        (
            "mELO k=4 stream",
            lambda: MELOModel(k=4, seed=0).fit(home=p1, away=p2, outcome=outcome, times=times),
        ),
    ]:
        seconds = timed(fn, repeats=3)
        print(f"{label:42s} {seconds * 1000:9.1f} {seconds / n * 1e6:10.2f}  ({seconds:.3f} s/run)")

    # Prediction throughput for an all-pairs matrix:
    rng = np.random.default_rng(1)
    n_players = 200
    c = rng.normal(size=(n_players, 2))
    start = time.perf_counter()
    from melo.omega import advantage_matrix

    for _ in range(100):
        advantage_matrix(c)
    seconds = (time.perf_counter() - start) / 100
    print(f"\nAdvantage matrix C Omega C' ({n_players}x2): {seconds * 1e6:.1f} us/solve")


if __name__ == "__main__":
    main()
