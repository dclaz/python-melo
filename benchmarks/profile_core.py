"""Run cProfile over the hot paths.

python benchmarks/profile_core.py
"""

from __future__ import annotations

import cProfile
import io
import pstats

from melo import fit_melo
from melo.datasets import load_afl


def main() -> None:
    afl = load_afl(as_frame=False)
    profile = cProfile.Profile()
    profile.enable()
    for _ in range(20):
        fit_melo(afl, k=1, save_history=True, seed=0)
    profile.disable()
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("cumtime").print_stats(18)
    print(stream.getvalue())


if __name__ == "__main__":
    main()
