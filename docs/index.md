# melo documentation

Multidimensional Elo ratings in Python, implementing
[Balduzzi et al. (2018)](https://arxiv.org/abs/1806.02643).

| Document | What it covers |
| --- | --- |
| [01 — Introduction](01_introduction.md) | Non-transitive ratings on RPS, RPSSL and RPSFW; Elo vs mELO; C-vectors, advantage matrices, signed-area and Schur geometry. |
| [02 — AFL application](02_afl.md) | 2009–2026 AFL archive: warm-up/validation/test splits, tuning, calibration, results. |
| [03 — Outcome noise](03_noise.md) | Noisy RPSFW (`kappa`), Brier-score surfaces over learning rates, signal-to-noise study. |
| [04 — Tutorial](04_tutorial.md) | End-to-end API tour: rating, forecasting, decomposition, initialisation, tuning, diagnostics, plots, Nash averaging, CLI, gotchas. |
| [05 — Performance](05_performance.md) | Benchmarks, cProfile hotspots, algorithmic choices and complexity. |
| [06 — API reference](06_api_reference.md) | Models, helpers, modules and CLI. |
| [07 — C-matrix initialisation](07_c_initialisation.md) | What the paper says and does not say, data-driven helpers, orthogonality diagnostics and an empirical study. |

Start with the [README on GitHub](https://github.com/dclaz/python-melo#readme)
if you just want to install and run the rock-paper-scissors example.

All figures in `docs/images/` are regenerated deterministically by:

```bash
python examples/generate_docs_assets.py
```
