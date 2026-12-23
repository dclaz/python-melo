"""Show C-matrix regularisation on the noisy AFL archive.

With eta_2=1 the k=2 C matrix grows without bound on AFL; max_c_norm and
c_decay keep it under control.
"""

from __future__ import annotations

import numpy as np

from melo import MELOModel
from melo.datasets import load_afl

afl = load_afl(as_frame=True)
configs = {
    "k=2, no regularisation": dict(k=2, seed=0),
    "k=2, max_c_norm=25": dict(k=2, max_c_norm=25.0, seed=0),
    "k=2, c_decay=0.05": dict(k=2, c_decay=0.05, seed=0),
    "k=2, eta_2=0.05": dict(k=2, eta_2=0.05, seed=0),
    "k=1, no regularisation": dict(k=1, seed=0),
}
print(f"{'configuration':28s} {'max |c_i|':>14s} {'log-loss':>10s}")
for label, kwargs in configs.items():
    model = MELOModel(**kwargs).fit(data=afl)
    max_norm = float(np.max(np.linalg.norm(model.c_matrix, axis=1)))
    print(f"{label:28s} {max_norm:14.2f} {model.log_loss:10.4f}")
