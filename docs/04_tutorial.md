# mELO tutorial

A guided tour from the core rating model to decomposition tools, C
initialisation, tuning, diagnostics, plots and the paper's Nash averaging.
Jump to what you need:

| | |
| --- | --- |
| [1. Setup and bundled data](#1-setup-and-bundled-data) | RPS, RPSSL, RPSFW, AFL |
| [2. The model API](#2-the-model-api) | `MELOModel`, `EloModel`, `fit` |
| [3. Online semantics and time](#3-online-semantics-and-time) | paper updates, timestamps, lag |
| [4. Ratings and leaderboards](#4-ratings-and-leaderboards) | `Rating`, `rate`, `add_matches` |
| [5. Predictions](#5-predictions) | `predict_proba`, `predict_win`, advantage |
| [6. Decomposition and C initialisation](#6-decomposition-and-c-initialisation) | Hodge, Schur, `estimate_c_matrix` |
| [7. Tuning and evaluation](#7-tuning-and-evaluation) | optimisation, grids, metrics |
| [8. Noise and simulation](#8-noise-and-simulation) | `kappa`, Brier surfaces |
| [9. Diagnostics](#9-diagnostics) | calibration, explanation, summaries |
| [10. Plots](#10-plots) | every figure helper |
| [11. Nash averaging](#11-nash-averaging) | paper Part 4 |
| [12. Command line](#12-command-line) | no-Python workflows |
| [13. Recipes and gotchas](#13-recipes-and-gotchas) | things that bite |

---

## 1. Setup and bundled data

Install directly from GitHub:

```bash
pip install "melo @ git+https://github.com/dclaz/python-melo.git"
# pin a tag or commit:
pip install "melo @ git+https://github.com/dclaz/python-melo.git@v0.1.0"
```

Or from a local clone:

```bash
git clone https://github.com/dclaz/python-melo.git
cd python-melo
pip install .                 # normal install
pip install -e ".[dev]"       # editable install for contributors
```

The package targets Python 3.12+ with NumPy, pandas 2+, SciPy and matplotlib.

```python
from melo.datasets import load_afl, load_rps, load_rpssl, load_rpsfw

rps = load_rps()            # 120 matches, 3 throws
rpssl = load_rpssl()        # 250 matches, 5 throws
rpsfw = load_rpsfw()        # 375 matches, 5 throws (needs k=2)
afl = load_afl()            # 3,533 AFL matches, 2009-06-19 to 2026-08-02
```

Every loader returns a pandas DataFrame by default.  Pass `as_frame=False` for
numpy arrays:

```python
afl_data = load_afl(as_frame=False)
afl_data.date, afl_data.season, afl_data.round, afl_data.round_label
afl_data.home_team, afl_data.away_team, afl_data.venue
afl_data.home_score, afl_data.away_score, afl_data.margin, afl_data.outcome
afl_data.final
```

`afl_data.time_index` gives the chronological 1-based match index.

---

## 2. The model API

The primary API is the pair of stateful classes `EloModel` and `MELOModel`.
They accept a whole history with `fit(...)` or stream results with `rate`,
`rate_result` and `add_matches`.

```python
from melo import EloModel, MELOModel

elo = EloModel().fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index)
melo = MELOModel(k=1).fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index)

melo.leaderboard(top=3)
melo.rating("PAPER")
melo.to_frame().round(1)
melo.predict_win([["PAPER"], ["ROCK"]])
melo.prediction_matrix(["PAPER", "ROCK", "SCISSORS"])
melo.advantage_matrix
```

`fit` accepts parallel arrays, a DataFrame or a mapping:

```python
model = MELOModel(k=1).fit(data=rps)                       # table object
model = EloModel().fit(
    home=rps.throw_1, away=rps.throw_2, outcome=rps.outcome, times=rps.time_index,
)
```

For a one-call functional style there are `fit_elo` and `fit_melo`:

```python
from melo import fit_elo, fit_melo

melo = fit_melo(rps, k=1)
elo = fit_elo(rps)
```

### Persistence and copying

Fitted models can be saved to JSON and restored.  The state includes ratings,
counters, C matrix, causal prediction records, available histories and the mELO
random-number generator state:

```python
model.save("melo-model.json")
from melo import load_model

restored = load_model("melo-model.json")
restored.rating("PAPER")

clone = model.copy()          # independent copy for experiments
payload = model.to_dict()     # plain JSON-serialisable dict
restored = MELOModel.from_dict(payload)
```


### Streaming results

```python
from melo import MELOModel

model = MELOModel(k=1, eta_1=16.0, eta_2=0.25, seed=42)
model.rate([["Carlton"], ["Geelong"]], at="2021-03-18")  # teams best-first
model.rate_result("Carlton", "Geelong", at="2021-03-18")
model.rate_result("Geelong", "Essendon", draw=True, at="2021-03-25")
model.add_matches(
    home=["Carlton", "Geelong"],
    away=["Essendon", "Carlton"],
    outcome=[1.0, 0.0],
    times=["2021-04-01", "2021-04-08"],
)
model.rating("Carlton")
model.leaderboard(top=5)
```

---

## 3. Online semantics and time

Matches are processed in **chronological order**, one at a time, exactly as in
the paper: the model predicts match `t` from the current state and then updates
the ratings and C vectors before predicting match `t+1`.  Equal timestamps are
processed in input order.  `model.predictions[t]` is always a genuine
pre-match forecast, so fitting on the full fixture list is a causal back-test.

* Numeric times (match index, round, day) are kept as-is.
* Dates, datetimes and ISO strings are converted to days since 1970.
* A rating-history snapshot is stored after each **unique** timestamp.
* `lag` is the number of periods since a player last competed (0 if they played
  in the latest period or have never played).

```python
model = EloModel(save_history=True)
model.add_matches(["a", "b", "c"], ["b", "c", "a"], [1.0, 0.0, 1.0], [1, 2, 3])
model.rating_history.shape    # (3 players, 3 periods, [rating, matches, lag])
model.periods                 # array([1., 2., 3.])
model.predictions             # causal pre-match forecasts
model.outcomes
model.log_loss
```

Predictions are aligned to the **input order** even if timestamps are
unsorted; history is ordered by time.

---

## 4. Ratings and leaderboards

A `Rating` is a frozen dataclass:

```python
r = melo.rating("Carlton")
r.name, r.rating, r.matches, r.wins, r.draws, r.losses, r.lag, r.rank
r.score, r.mu            # aliases of r.rating (bscores / openskill naming)
r.ordinal()              # identity by default; use scale/target to rescale
r.c_vector               # 2k-vector for mELO, None for Elo
```

* `model.rating(name)` returns an initial rating for unknown players (pass
  `default=False` to raise `KeyError` instead).
* `model.ratings(names=None)` returns players in model id order with ranks.
* `model.leaderboard(top=None)` sorts best-first.
* `model.to_frame()` returns lowercase columns
  `player, rating, matches, wins, draws, losses, lag` (plus `c_1, ..., c_2k`
  for mELO).

Ratings are zero-centred by default (`initial_rating=0`).  Counters count
exact `0`, `0.5`, `1` outcomes as losses, draws and wins.  Continuous outcomes
in `[0, 1]` still update ratings but are not assigned to Win/Draw/Loss.

`weight` scales the learning step for a match (or a fixture list):

```python
model = EloModel()
model.rate_result("a", "b", at=1, weight=2.0)   # double learning step
```

Multi-member teams are supported in `rate` and `predict_win` through their
equal-weight average state: every member of a winning/losing team receives the
team update and a match count.

---

## 5. Predictions

### Pairwise probabilities

```python
predictions = model.predict_proba(
    home, away,
    *,
    min_games=0,
    default_ratings=None,
    player1_advantage=None,
    threshold=None,
)
```

`home` and `away` are equal-length sequences of player names.  `min_games`
guards against under-trained sides: with `min_games > 0`, sides with fewer
matches get `default_ratings` if supplied, otherwise the prediction is `NaN`.
`threshold` returns `0.0/1.0` classifications instead of probabilities.

```python
head = rps.head(6)
melo.predict_proba(head.throw_1, head.throw_2).round(3)
# array([0.999, 0.999, 0.999, 0.001, 0.001, 0.001])
```

### Pairwise and multi-way win probabilities

```python
model.predict_win([["PAPER"], ["ROCK"]])                 # [p, 1-p]
model.predict_win([["PAPER"], ["ROCK"], ["SCISSORS"]])   # sums to 1
model.predict_rank([["PAPER"], ["ROCK"], ["SCISSORS"]])  # [(rank, prob), ...]
model.prediction_matrix(["PAPER", "ROCK", "SCISSORS"], decimals=3)
```

With two teams the probability comes from the model's pairwise rule with team
0 in the first-player slot.  With more than two teams, pairwise probabilities
are averaged per team and normalised.

### The advantage matrix

```python
A = melo.advantage_matrix                      # all players, model order
A = melo.advantage_submatrix(["PAPER", "ROCK"])
melo.advantage_for("PAPER", "ROCK")            # c_PAPER Omega c_ROCK
```

The prediction logit is `alpha * (r_i + advantage - r_j + interaction)`:

```python
from melo import explain_prediction

explain_prediction(melo, "PAPER", "ROCK")
# {'rating_difference': 9.35, 'player1_advantage': 0.0,
#  'interaction': 1134.46, 'logit': 6.58, 'probability': 0.9986, ...}
```

---

## 6. Decomposition and C initialisation

The paper's algebraic toolkit is exposed on antisymmetric matrices:

```python
import numpy as np
from melo import grad, div, rot, curl, hodge_decomposition, schur_decomposition
from melo import omega_matrix, estimate_advantage_matrix, estimate_c_matrix, required_k

r = np.array([3.0, 1.0, -1.0, -3.0])
G = grad(r)                          # r 1' - 1 r'
h = hodge_decomposition(G)           # transitive + cyclic = original
h.ratings                            # divergence, the Elo ratings implied by the flow

W = omega_matrix(2)                  # 4x4 block-diagonal signed-area matrix
A = estimate_advantage_matrix(rps)   # empirical logit matrix, Elo-rating scale
s = schur_decomposition(A)           # A = q @ lambda_matrix @ q.T
required_k(A)                        # 1 for RPS, 2 for RPSFW
est = estimate_c_matrix(A, k=1)
est.c_matrix, est.error, est.required_k, est.reconstruction
```

`estimate_c_matrix` is the deterministic optimal rank-`2k` antisymmetric
approximation via the real Schur decomposition.  For `k >= required_k` the
reconstruction error is zero; for smaller `k` it keeps the largest blocks.

### Data-driven initialisation

The paper derives C from the Schur decomposition of the cyclic component but
does not prescribe random initialisation.  `estimate_c_from_data` implements
the full recipe (Hodge split → Schur on the cyclic part, per Appendix F.3):

```python
from melo import estimate_c_from_data, orthogonality_diagnostics

init = estimate_c_from_data(rpsfw, k=2)       # cyclic_only=True by default
init.players, init.ratings, init.required_k, init.error
init.to_records()                             # rating records for initial_ratings=
init.c_matrix                                 # n x 2k matrix for initial_c_matrix=
orthogonality_diagnostics(init.c_matrix, init.ratings)

warm = MELOModel(k=2).fit(
    data=rpsfw,
    initial_c_matrix=init.c_matrix,
    initial_ratings=init.to_records(),
)
```

Options include `cyclic_only=False` (factor all of `A`), `smoothing` for 0/1
empirical probabilities, and `clip`/`alpha`/`tol`.  See
[07_c_initialisation.md](07_c_initialisation.md) for the full investigation.

### Regularising C

On noisy data a large `eta_2` can make C grow without bound.  Two optional
constraints are available:

- `c_decay`: multiplicative shrinkage applied to both players' C rows after
  each match (e.g. `0.01`–`0.05` on AFL).
- `max_c_norm`: hard L2-norm ceiling on every player's C row after each update.

```python
regularised = MELOModel(k=2, eta_2=1.0, max_c_norm=25.0).fit(data=afl)
decayed = MELOModel(k=2, eta_2=1.0, c_decay=0.05).fit(data=afl)
```

Use `plot_c_norms(model)` to inspect the C row norms over time.

---

## 7. Tuning and evaluation

### Metrics

```python
from melo import evaluate, log_loss, brier_score, accuracy, diebold_mariano

evaluate(outcome, prediction)   # dict with n, log_loss, brier_score, accuracy, ...
log_loss(outcome, prediction)
brier_score(outcome, prediction)
accuracy(outcome, prediction)   # p >= 0.5 predicts a win; draws are not correct
stat, p = diebold_mariano(loss_a, loss_b)
```

### Grid search

```python
from melo import grid_search

search = grid_search(
    rpsfw, {"k": [1, 2], "eta_2": [0.05, 0.2, 0.8]},
    model="melo",
    base_params={"eta_1": 16.0, "seed": 0},
    metric="log_loss",           # or "brier_score", "accuracy"
    evaluation=(100, 375),       # optional positional slice / mask
)
search.best_params
search.top(3)
search.sensitivity("eta_2")
search.best_model                # refitted winning model
```

`evaluation` is a slice or `(start, stop)` of positional match indices, a
boolean mask, or an index array.  Because predictions are causal, scoring a
slice of a fitted model is leak-free.

### Backtesting and model comparison

```python
from melo import BacktestResult, ModelComparison, compare_models, walk_forward

result = walk_forward(
    rpsfw, model="melo", k=2, eta_1=16.0, eta_2=0.2,
    evaluation=slice(100, 375),
)
result.metrics()                    # log_loss, brier_score, accuracy, n
result.losses("log_loss")           # per-match losses
result.to_frame()

comparison = compare_models(
    {"Elo": elo_model, "mELO k=1": melo_model},
    evaluation=(100, 375),
    baseline="Elo",
)
comparison.to_frame()
comparison.best_model_name
comparison.diebold_mariano("mELO k=1", "Elo")
```

`walk_forward` fits a causal online model and returns a `BacktestResult`;
`compare_models` compares already-fitted models on the same prediction window
and can attach paired Diebold–Mariano statistics against a baseline.

### Continuous optimisation

```python
from melo import optimize_hyperparameters, refit_best

result = optimize_hyperparameters(
    rpsfw, model="melo", initial=[16.0, 0.2, 0.0],
    bounds=[(0.1, 100.0), (0.01, 2.0), (-20.0, 20.0)],
    base_params={"k": 2, "seed": 0},
    metric="log_loss",
)
result.params, result.score, result.nfev
best = refit_best(rpsfw, result.params, model="melo")
```

Defaults optimise `(eta, player1_advantage)` for Elo and
`(eta_1, eta_2, player1_advantage)` for mELO.

---

## 8. Noise and simulation

```python
import numpy as np
from melo import flip_outcomes, signal_to_noise_ratio
from melo.simulation import (
    simulate_rpsfw, rpsfw_test_data, rpsfw_true_probabilities,
    brier_against_truth, brier_surface, noise_brier_curve,
)

y_noisy = flip_outcomes([0, 1, 0.5, 1], flip_probability=0.1, rng=0)
signal_to_noise_ratio(0.1)          # 1.333...

data = simulate_rpsfw(1000, kappa=0.1, seed=231)
test = rpsfw_test_data(kappa=0.1)   # outcome column holds true p*
surface = brier_surface(data, test, eta_1_values=[10, 20, 30],
                        eta_2_values=[0.05, 0.2], k=2, seed=0)
curve = noise_brier_curve([0.05, 0.2], [500, 1000], k=2,
                          eta_1=16, eta_2=0.25, replications=2, seed=231)
```

See [03_noise.md](03_noise.md) for the full experiment and figures.

---

## 9. Diagnostics

```python
from melo import (
    calibration_curve, explain_prediction, model_summary, head_to_head,
    prediction_components,
)

curve = calibration_curve(outcome, prediction, bins=10, strategy="uniform")
curve.to_frame()
model_summary(model)                       # players, matches, log_loss, k, ...
head_to_head(rps, "PAPER", "ROCK")         # games, wins, draws, win rate
components = prediction_components(model, home, away)
components["variance_share_rating"]        # fraction of logit variance from ratings
```

---

## 10. Plots

Every plotting helper accepts an optional `ax` and returns the axes it drew on
(or an array of axes for faceted plots).

```python
from melo.plotting import (
    plot_ratings, plot_c_vectors, plot_advantage_matrix,
    plot_prediction_matrix, plot_dominance_graph,
    plot_schur_geometry, plot_melo_geometry, plot_noise_surface,
    plot_noise_curve, plot_calibration, plot_tuning,
    plot_c_norms, plot_learning_curve, plot_model_comparison,
)

model = MELOModel(k=2).fit(data=rpsfw, save_history=True)
names = ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]
plot_ratings(model, top=5)
plot_c_vectors(model, players=names)
plot_advantage_matrix(model)
plot_prediction_matrix(model.prediction_matrix(names), names)
plot_dominance_graph(["PAPER", "ROCK", "SCISSORS"],
                     [[0.5, 1, 0], [0, 0.5, 1], [1, 0, 0.5]])
plot_melo_geometry(model.c_matrix, names)
plot_schur_geometry(estimate_advantage_matrix(rps),
                    estimate_advantage_matrix(rpsfw)[:3, :3])
plot_noise_surface(surface, [10, 20, 30], [0.05, 0.2])
plot_noise_curve(curve)
plot_calibration(outcome, prediction, confidence_bands=True)
plot_tuning(search, key="eta_2")
plot_c_norms(model)                     # max and RMS C-row norms over time
plot_learning_curve(model, window=50)   # rolling causal loss
plot_model_comparison(comparison)       # bar chart from compare_models()
```

`plot_ratings` and `plot_c_vectors` require `save_history=True`.

---

## 11. Nash averaging

```python
from melo import maxent_nash, redundancy_example

C, A_redundant = redundancy_example()
maxent_nash(C).probability
# array([0.33333333, 0.33333333, 0.33333333])
maxent_nash(A_redundant).probability
# array([0.3333, 0.3333, 0.1667, 0.1667])  — redundant copy split evenly
```

`NashResult` exposes `.probability`, `.nash_average`, `.support`, `.entropy`,
`.regret` and `.as_dict()`.

---

## 12. Command line

```bash
melo info
melo rate --data rps --model melo --k 1 --top 10
melo predict --data rps --model melo --k 1 --pair PAPER ROCK
melo tune --data rpsfw --k 2 --format json
```

`--data` accepts `rps`, `rpssl`, `rpsfw`, `afl`, or a CSV path.  Use
`--initial-rating`, `--player1-advantage`, `--eta`, `--c-eta` to configure the
model.

---

## 13. Recipes and gotchas

* **Reproducibility**: `MELOModel` defaults to `seed=0`; pass `seed=None` for
  a fresh random C matrix.  For data-driven initialisation use
  `estimate_c_from_data` and pass `initial_c_matrix` + `initial_ratings`.
* **Choosing `k`**: RPS needs `k=1`; RPSFW needs `k=2`.  Start with `k=1` and
  increase if cyclic predictions remain wrong.
* **`predictions` vs `predict_proba`**: `model.predictions` are the causal
  in-sample forecasts made during fitting; `model.predict_proba(home, away)`
  uses the final fitted state for queries or retrodictions.
* **`min_games`**: `predict_proba` defaults to `0`; pass `min_games=15` to
  treat under-trained sides as unrated (`NaN` unless `default_ratings` set).
* **`initial_ratings` / `initial_c_matrix`**: warm-start from a previous
  model, a list of `Rating`s/records, a mapping, a DataFrame, or an
  `(n, 2k)` matrix.  Mapping/DataFrame keys align rows by player name.
* **Unsorted data**: predictions are scattered back to input order; history
  times are sorted.
* **Weights** multiply the learning step for both ratings and, in mELO, C.
* **C instability on noisy data**: keep `eta_2` small (e.g. 0.05–0.25 for
  AFL), initialise from data, tune on a validation window, or enable
  `c_decay` / `max_c_norm`; large `eta_2` can blow C up.
* **Persistence**: `model.save(path)` writes JSON; `load_model(path)` restores
  the full state including RNG state; `model.copy()` gives an independent
  clone.
