# Changelog

## 0.1.0

Initial Python implementation of multidimensional Elo ratings.

* `EloModel` / `MELOModel` stateful models following openskill.py and
  `bscores` conventions (`rate`, `rate_result`, `add_matches`, `rating`,
  `ratings`, `leaderboard`, `predict_win`, `predict_rank`).
* Convenience functions: `fit_elo`, `fit_melo`, `prediction_matrix`,
  `omega_matrix`, `estimate_advantage_matrix`,
  `estimate_c_matrix`, `sigmoid`, `flip_outcomes`.
* Paper-accurate online gradient updates (Appendix E) for both ratings and the
  C matrix, generalised to `k` blocks; zero-centred ratings and paper defaults
  (`eta=16`, `eta_1=16`, `eta_2=1`).
* Antisymmetric algebra: `grad`, `div`, `rot`, `curl`, Hodge decomposition,
  real Schur decomposition, optimal deterministic C estimation.
* Data-driven initialisation: `estimate_c_from_data` (Hodge transitive/cyclic
  split then Schur), `orthogonality_diagnostics`, optional probability
  smoothing, and a convergence study.
* Bundled datasets: rock-paper-scissors, unordered RPS,
  rock-paper-scissors-Spock-lizard, rock-paper-scissors-fire-water and 3,533
  AFL matches from 2009 through 2026 with venues, scores, margins and rounds.
* Metrics, calibration diagnostics, hyperparameter optimiser and grid search,
  noise simulation and Brier surfaces.
* Matplotlib plotting helpers including dominance graphs, signed-area
  geometry, Schur geometry, history/C plots and heatmaps.
* Max-entropy Nash averaging.
* CLI (`melo`) and full documentation with generated figures.
* Performance: ~1–3 µs per match update on synthetic streams; profiled and
  benchmarked in `benchmarks/`.

### Requirements

* Python >= 3.12, pandas >= 2, current numpy, SciPy and matplotlib.
* Newer AFL archive (2009–2026), updated examples/figures/docs.
* Cleaned the public API and documentation.

### Completeness additions

* Optional C-matrix regularisation: `c_decay` (row shrinkage per match) and
  `max_c_norm` (L2-norm ceiling), with `plot_c_norms` diagnostic.
* Model persistence: `to_dict()`, `from_dict()`, `save(path)`,
  `load_model(path)` and `copy()`; JSON format preserves ratings, counters,
  C state, histories, prediction records and mELO RNG state.
* Evaluation helpers: `walk_forward` / `BacktestResult` and
  `compare_models` / `ModelComparison` with per-match losses and paired
  Diebold-Mariano tests.
* New plots: `plot_c_norms`, `plot_learning_curve`, `plot_model_comparison`
  and optional `confidence_bands` in `plot_calibration`.
* New examples: `regularised_c.py`, `streaming_fixtures.py`,
  `compare_models.py` and `quickstart.ipynb`.
* GitHub Actions CI (tests/coverage/lint/mypy/docs/build on Python 3.12/3.13)
  and tag-triggered PyPI trusted-publishing release workflow.
