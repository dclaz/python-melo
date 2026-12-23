"""The paper's max-entropy Nash averaging examples (Sect. 4)."""

from __future__ import annotations

import numpy as np

from melo import maxent_nash, redundancy_example

C, A_redundant = redundancy_example()
print("Rock-paper-scissors Nash:", maxent_nash(C).probability.round(3))
print("Redundant copy Nash:     ", maxent_nash(A_redundant).probability.round(3))
print("Nash averages (should be zero):", maxent_nash(A_redundant).nash_average.round(8))

C3 = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]], dtype=float)
T = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=float)
for eps in (0.0, 0.3, 0.6):
    print(f"C + {eps} T ->", maxent_nash(C3 + eps * T).probability.round(4))
