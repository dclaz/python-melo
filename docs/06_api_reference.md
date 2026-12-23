# API reference

Everything below is importable from the top-level `melo` package unless a
module path is shown.

## Models

```python
from melo import EloModel, MELOModel, Rating, fit_elo, fit_melo
```

| Object | Purpose |
| --- | --- |
| `EloModel(*, initial_rating=0.0, eta=16.0, player1_advantage=0.0, save_history=False, track_predictions=True)` | Stateful Elo model |
| `MELOModel(*, k=1, initial_rating=0.0, eta_1=16.0, eta_2=1.0, player1_advantage=0.0, initial_c_matrix=None, c_decay=0.0, max_c_norm=None, seed=0, save_history=False, track_predictions=True)` | Stateful mELO model with optional C regularisation |
| `fit_elo(match_data, *, initial_ratings=None, initial_rating=0.0, eta=16.0, player1_advantage=0.0, save_history=True, sort=True)` | Fit Elo in one call |
| `fit_melo(match_data, *, initial_ratings=None, initial_c_matrix=None, initial_rating=0.0, k=None, eta_1=16.0, eta_2=1.0, player1_advantage=0.0, c_decay=0.0, max_c_norm=None, save_history=True, sort=True, seed=0)` | Fit mELO in one call |
| `Rating(name, rating, matches=0, wins=0.0, draws=0.0, losses=0.0, lag=0, rank=None, c_vector=None)` | Frozen rating record |

`Rating` exposes `.score` and `.mu` aliases for `.rating`, and
`.ordinal(scale=1.0, target=0.0)`.

### Common model methods

| Method / property | Description |
| --- | --- |
| `fit(home=None, away=None, outcome=None, times=None, *, data=None, player1_advantage=None, weights=None, save_history=None, sort=True, initial_ratings=None, initial_rating=None, ...)` | Fit parallel arrays or a table passed as `data=`/positionally; returns `self` |
| `rate(teams, *, ranks=None, at=None, weight=1.0, player1_advantage=None)` | Record one match; teams best-first unless `ranks` given |
| `rate_result(winner, loser, *, at=None, weight=1.0, draw=False, player1_advantage=None)` | Record one head-to-head result |
| `add_matches(home, away, outcome, times=None, *, weights=None, player1_advantage=None)` | Record a fixture list online |
| `rate_many(...)` | Alias for `add_matches` |
| `rating(name, *, default=True)` | Current `Rating` (unknown -> initial when `default`) |
| `ratings(names=None, *, ranked=True)` | List of `Rating`s in model id order with ranks |
| `leaderboard(top=None)` | Best-first list of `Rating`s |
| `predict_proba(home, away, *, min_games=0, default_ratings=None, player1_advantage=None, threshold=None)` | Paired win probabilities |
| `predict_win(teams, *, player1_advantage=None)` | Win probabilities for 2+ teams |
| `predict_rank(teams, *, player1_advantage=None, tie_tol=1e-9)` | Dense 1-based ranks and probabilities |
| `prediction_matrix(agents, *, decimals=4, as_frame=False, min_games=0, default_ratings=None, player1_advantage=None)` | Pairwise win-probability matrix |
| `to_frame(sort=None)` | pandas DataFrame of current ratings (plus `c_*` for mELO) |
| `to_dict()` / `from_dict(payload)` | JSON-serialisable full state / rebuild model |
| `save(path)` / `load_model(path)` | Persist and restore full model state as JSON |
| `copy()` | Independent deep copy of the model |
| `predictions`, `outcomes`, `log_loss` | Causal pre-match forecasts and loss |
| `rating_history`, `periods` | Rating history `(players, periods, [rating, matches, lag])` and period labels |
| `players`, `__len__`, `__contains__` | Container protocol |

### mELO-only properties

| Property / method | Description |
| --- | --- |
| `k`, `eta_1`, `eta_2` | Model configuration (`eta` aliases `eta_1`) |
| `c_decay`, `max_c_norm` | Optional C-row decay per match and L2-norm ceiling |
| `c_matrix` | Current `n x 2k` C matrix (copy) |
| `c_history` | C history `(players, periods, 2k)` |
| `advantage_matrix` | `A = C Omega C'` |
| `advantage_submatrix(names=None)` | Advantage matrix for selected players |
| `advantage_for(player_1, player_2)` | `c_1 Omega c_2'` |

### Helpers

| Function | Description |
| --- | --- |
| `prediction_matrix(model, agents, *, decimals=4, as_frame=False, ...)` | Pairwise probability matrix |
| `sigmoid(x)` | Numerically stable logistic sigmoid |

## Omega and decomposition

```python
from melo import (
    omega_matrix, advantage_matrix, omega_apply, signed_area,
    grad, div, rot, curl, hodge_decomposition, schur_decomposition,
    required_k, empirical_probability_matrix, estimate_advantage_matrix,
    estimate_c_matrix, estimate_c_from_data, CEstimate, CInitialization,
    orthogonality_diagnostics,
)
```

| Function / class | Description |
| --- | --- |
| `omega_matrix(k)` | `2k x 2k` block-diagonal signed-area matrix |
| `omega_apply(vectors, k=None)` | Apply Omega blockwise |
| `signed_area(c_i, c_j)` | `c_i Omega c_j'` |
| `advantage_matrix(c_matrix, k=None)` | `A = C Omega C'` |
| `grad(r)`, `div(A)`, `rot(A)`, `curl(A)` | Combinatorial Hodge operators |
| `hodge_decomposition(A)` | `HodgeDecomposition(ratings, transitive, cyclic)` |
| `schur_decomposition(A)` | `SchurDecomposition(q, lambda_matrix, lambdas, rank)` |
| `required_k(A)` | Number of 2-D Schur blocks needed exactly |
| `empirical_probability_matrix(data, *, players=None, smoothing=0)` | Observed pairwise probabilities and games |
| `estimate_advantage_matrix(data, *, alpha=log(10)/400, clip=1000, players=None, smoothing=0)` | Empirical logit advantage matrix |
| `estimate_c_matrix(A, k=1)` | Optimal Schur low-rank C of a skew matrix; returns `CEstimate(c_matrix, error, required_k, lambdas)` |
| `estimate_c_from_data(data, k=1, *, cyclic_only=True, alpha=log(10)/400, clip=1000, players=None, smoothing=0)` | Hodge + Schur initialisation; returns `CInitialization` |
| `orthogonality_diagnostics(c_matrix, ratings=None)` | Orthogonality/centring diagnostics |

`CInitialization` fields: `players`, `ratings`, `c_matrix`, `advantage_matrix`,
`cyclic`, `error`, `required_k`, `lambdas`, `cyclic_only`; methods
`rating_map()`, `c_by_player()`, `to_records()`, `to_ratings()`.

## Datasets

| Function | Shape |
| --- | --- |
| `load_rps(as_frame=True)` | 120 rock-paper-scissors matches |
| `load_unordered_rps(as_frame=True)` | shuffled RPS |
| `load_rpssl(as_frame=True)` | 250 rock-paper-scissors-Spock-lizard matches |
| `load_rpsfw(as_frame=True)` | 375 rock-paper-scissors-fire-water matches |
| `load_afl(as_frame=True)` | 3,533 AFL matches, 2009-06-19 to 2026-08-02 |

`load_afl(as_frame=False)` returns `AFLMatchData` with fields `date`,
`date_time`, `season`, `round`, `home_team`, `away_team`, `venue`,
`home_score`, `away_score`, `margin`, `outcome`, `final`, plus properties
`teams`, `time_index`, `player_1`, `player_2`, `round_label`.

## Metrics

| Function | Description |
| --- | --- |
| `log_loss(outcome, prediction, tol=...)` | Mean binary cross-entropy |
| `brier_score(outcome, prediction)` | Mean squared probability error |
| `accuracy(outcome, prediction)` | Thresholded classification rate |
| `classification_error(outcome, prediction)` | `1 - accuracy` |
| `evaluate(outcome, prediction)` | Dict of all metrics plus `n` |
| `diebold_mariano(loss_a, loss_b, *, horizon=1, small_sample=True)` | Forecast comparison test |

## Tuning and evaluation

| Function / class | Description |
| --- | --- |
| `fit_model(data, *, model="melo", **params)` | Build and fit a fresh model |
| `grid_search(data, grid, *, model="melo", base_params=None, metric="log_loss", evaluation=None, keep_best_model=True)` | Exhaustive grid search |
| `optimize_hyperparameters(data, *, model="melo", initial, bounds=None, method="L-BFGS-B", param_names=None, evaluation=None, metric="log_loss", base_params=None, seed=1337, options=None)` | SciPy optimisation |
| `refit_best(data, best_params, *, model="melo")` | Refit from a parameter dict |
| `walk_forward(data, *, model="melo", evaluation=None, keep_model=True, **params)` | Fit and return a causal `BacktestResult` |
| `compare_models(models, *, evaluation=None, metric="log_loss", baseline=None)` | Compare fitted models, metrics and Diebold-Mariano tests |
| `TuningResult`, `OptimizationResult`, `BacktestResult`, `ModelComparison` | Result containers |

Default optimised names are `("eta", "player1_advantage")` for Elo and
`("eta_1", "eta_2", "player1_advantage")` for mELO.

## Diagnostics

| Function / class | Description |
| --- | --- |
| `calibration_curve(outcome, prediction, *, bins=10, strategy="uniform")` | Reliability data |
| `reliability_table(...)` | `calibration_curve(...).to_frame()` |
| `explain_prediction(model, player_1, player_2, *, player1_advantage=None)` | Additive logit breakdown for one match |
| `prediction_components(model, home, away, *, player1_advantage=None)` | Vectorised rating/interaction prediction decomposition |
| `model_summary(model)` | Compact model statistics |
| `head_to_head(data, player_a, player_b)` | Observed head-to-head record |

## Noise and simulation

| Function / class | Description |
| --- | --- |
| `flip_outcomes(outcomes, flip_probability=0.1, *, rng=None)` | Flip binary outcomes / resolve draws |
| `signal_to_noise_ratio(kappa)` | `|0.5-kappa| / sqrt(kappa(1-kappa))` |
| `rpsfw_true_probabilities(kappa=0)` | 5x5 true win-probability matrix |
| `simulate_rpsfw(n=1000, kappa=0, *, seed=None, as_frame=True)` | Simulate noisy RPSFW matches |
| `rpsfw_test_data(kappa=0, *, as_frame=True)` | 25 ordered pairs with true probabilities |
| `brier_against_truth(model, test_data)` | Brier score against true probabilities |
| `brier_surface(data, test_data, eta_1_values, eta_2_values, *, k=2, player1_advantage=0, seed=0)` | Grid of Brier scores |
| `noise_brier_curve(kappas, sizes, *, k=2, eta_1=16, eta_2=0.1, replications=5, seed=231)` | Averaged Brier over noise and sample size |
| `NoiseCurveResult` | `.to_frame()` container |

## Plotting (`melo.plotting`)

`plot_ratings`, `plot_c_vectors`, `plot_advantage_matrix`,
`plot_prediction_matrix`, `plot_dominance_graph`, `plot_schur_geometry`,
`plot_melo_geometry`, `plot_noise_surface`, `plot_noise_curve`,
`plot_calibration(..., confidence_bands=False)`, `plot_tuning`,
`plot_c_norms`, `plot_learning_curve`, `plot_model_comparison`.

## Nash averaging (`melo.nash`)

`maxent_nash(A, *, tol=1e-10, players=None, maxiter=2000)`,
`nash_averaging(A, *, players=None, tol=1e-10)`, `redundancy_example()`,
`NashResult(probability, nash_average, A, players)` with `.support`,
`.entropy`, `.regret`, `.as_dict()`.

## Command line

```bash
melo info
melo rate --data rps --model melo --k 1 --top 10
melo predict --data rps --model melo --k 1 --pair PAPER ROCK
melo tune --data rpsfw --k 2 --format json
```

Common options: `--initial-rating`, `--player1-advantage`, `--eta`,
`--c-eta`, `--seed`, `--history`.

## Design notes

* **Online updates.**  Predictions and updates are strictly per match in
  chronological order, as in the paper's gradient steps.  Equal timestamps are
  processed in input order; history has one snapshot per unique timestamp.
* **Rating scale.**  Ratings are zero-centred (`initial_rating=0`) and
  predictions use `alpha = log(10)/400`; `eta` values are in Elo rating points.
  Defaults `eta=16`, `eta_1=16`, `eta_2=1` follow the paper.
* **C initialisation.**  Random `Uniform(-10, 10)` initialisation is available
  for exploration (`seed=0` by default); for production use the deterministic
  Hodge + Schur helper `estimate_c_from_data`.
* **Empirical logits.**  Zero or one empirical probabilities need clipping or
  pseudocount smoothing; both are configurable (`clip`, `smoothing`).
* **C stability.**  `eta_2` controls how fast C adapts.  Large values can
  diverge on noisy data; tune it on validation data or regularise/initialise C.
