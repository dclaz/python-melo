# melo

**Multidimensional Elo (mELO) ratings for cyclic and non-transitive contests.**

`melo` is a fast, typed Python implementation of the mELO rating system of
Balduzzi, Tuyls, Perolat & Graepel (NeurIPS 2018), *Re-evaluating Evaluation*
([arXiv:1806.02643](https://arxiv.org/abs/1806.02643)).  It extends Elo with a
small interaction vector per player so that rock-paper-scissors-like dynamics
can be modelled, rated and predicted.

The API follows [openskill.py](https://github.com/vivekjoshy/openskill.py) and
[bscores](https://github.com/dclaz/bscores): stateful `MELOModel` / `EloModel`
classes with `fit`, `rate`, `rate_result`, `add_matches`, `rating`,
`leaderboard`, `predict_win`, `predict_proba`, `predict_rank` and
`prediction_matrix`, plus bundled datasets, diagnostics, tuning, simulation,
data-driven C initialisation and plots.

Built for **Python >= 3.12** with **pandas >= 2**, NumPy, SciPy and matplotlib.

---

## Why mELO?

Balduzzi et al. argue an evaluation method should be:

* **P1. Invariant** — redundant copies of an agent or task should not change
  the evaluation.
* **P2. Continuous** — small changes in data should make small differences.
* **P3. Interpretable** — the procedure should agree with intuition.

Standard Elo is transitive by construction: one scalar per player.  In
rock-paper-scissors all three throws receive the same Elo rating and Elo
predicts 0.5 for every pair.

```mermaid
flowchart LR
    PAPER(("<span style='display:inline-block;width:9ch;text-align:center'>PAPER</span>"))
    ROCK(("<span style='display:inline-block;width:9ch;text-align:center'>ROCK</span>"))
    SCISSORS(("<span style='display:inline-block;width:9ch;text-align:center'>SCISSORS</span>"))
    PAPER --> ROCK
    ROCK --> SCISSORS
    SCISSORS --> PAPER
```

mELO adds a `2k`-dimensional vector `c_i` per player and predicts

$$
\hat p_{ij} = \sigma\!\left(\alpha\left(r_i + \gamma_i - r_j + \mathbf c_i \Omega_{2k} \mathbf c_j^\top\right)\right),
\qquad
\Omega_{2k} = \sum_{b=1}^{k}
\left(\mathbf e_{2b-1}\mathbf e_{2b}^\top - \mathbf e_{2b}\mathbf e_{2b-1}^\top\right),
$$

where `sigma(x) = 1 / (1 + exp(-x))`, `alpha = log(10) / 400`, and
`c_i Omega c_j'` is a sum of signed parallelogram areas — exactly the
non-transitive part of the pairwise log-odds matrix.  The advantage matrix
`A = C Omega C'` is skew-symmetric.

Online updates follow the paper's gradient step:

$$
r_i \leftarrow r_i + \eta_1 \delta, \qquad r_j \leftarrow r_j - \eta_1 \delta,
$$
$$
\mathbf c_i \leftarrow \mathbf c_i + \eta_2 \delta\,(\Omega \mathbf c_j), \qquad
\mathbf c_j \leftarrow \mathbf c_j - \eta_2 \delta\,(\Omega \mathbf c_i),
\qquad \delta = y_{ij} - \hat p_{ij}.
$$

Defaults follow the paper: zero-centred ratings (`initial_rating=0`), Elo
`eta=16`, mELO `eta_1=16`, `eta_2=1`.  Updates are applied online after every
match in chronological order.

---

## Installation

Requires Python 3.12+, NumPy, pandas 2+, SciPy and matplotlib.  Installing
pulls those dependencies automatically.

### Install directly from GitHub (recommended for users)

```bash
# latest from the default branch
pip install "melo @ git+https://github.com/dclaz/python-melo.git"

# or, equivalently:
pip install "git+https://github.com/dclaz/python-melo.git"

# a specific tag, branch or commit (recommended for reproducibility)
pip install "melo @ git+https://github.com/dclaz/python-melo.git@v0.1.0"
pip install "melo @ git+https://github.com/dclaz/python-melo.git@main"
pip install "melo @ git+https://github.com/dclaz/python-melo.git@<commit-sha>"
```

This builds the package from source and installs the `melo` import and the
`melo` console command.  With `uv`:

```bash
uv pip install "git+https://github.com/dclaz/python-melo.git"
# or, inside a uv project:
uv add "melo @ git+https://github.com/dclaz/python-melo.git"
```

### Install from a local checkout

```bash
git clone https://github.com/dclaz/python-melo.git
cd python-melo

# normal (non-editable) install
pip install .

# build a wheel and install it
python -m build
pip install dist/melo-0.1.0-py3-none-any.whl
```

### Editable install for development

`pip install -e .` is the **editable developer** workflow: it links the
installed package to your working tree so edits take effect without
reinstalling.  It is meant for contributors, not end users:

```bash
git clone https://github.com/dclaz/python-melo.git
cd python-melo
pip install -e ".[dev]"      # editable install plus test/lint/type tools
pytest
```

To include the dev extras when installing from GitHub directly:

```bash
pip install "melo[dev] @ git+https://github.com/dclaz/python-melo.git"
```

To build the documentation site locally, install the `docs` extra:

```bash
pip install -e ".[docs]"
mkdocs serve
```

### PyPI

`pip install melo` is the simplest option once a release is published to
PyPI; the GitHub commands above are the way to install the current source in
the meantime.

---

## Quick start: rock-paper-scissors

```python
from melo import MELOModel
from melo.datasets import load_rps

rps = load_rps()
model = MELOModel(k=1).fit(
    rps.throw_1, rps.throw_2, rps.outcome, rps.time_index
)

model.leaderboard(top=3)
# [Rating(name='PAPER', rating=5.53007, matches=80, rank=1),
#  Rating(name='SCISSORS', rating=-1.70989, matches=80, rank=2),
#  Rating(name='ROCK', rating=-3.82018, matches=80, rank=3)]

model.rating("PAPER")
# Rating(name='PAPER', rating=5.53007, matches=80)

model.predict_win([["PAPER"], ["ROCK"]])
# [0.9986200244575556, 0.0013799755424444005]

model.prediction_matrix(["PAPER", "ROCK", "SCISSORS"], decimals=3)
# array([[0.5  , 0.999, 0.001],
#        [0.001, 0.5  , 0.999],
#        [0.999, 0.001, 0.5  ]])
```

By contrast, plain Elo cannot see the cycle:

```python
from melo import EloModel

elo = EloModel().fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index)
elo.to_frame().round(1)
#    player  rating  matches  wins  draws  losses  lag
# SCISSORS     2.6       80  40.0    0.0    40.0    0
#     ROCK     2.6       80  40.0    0.0    40.0    1
#    PAPER    -5.1       80  40.0    0.0    40.0    0

head = rps.head(6)
elo.predict_proba(head.throw_1, head.throw_2).round(3)
# array([0.489, 0.5  , 0.511, 0.511, 0.5  , 0.489])
```

More complex intransitivity needs larger `k`.  In
rock-paper-scissors-fire-water (fire beats everything except water; water
loses to everything except fire), `k=1` fails on several pairs while `k=2`
recovers every rule:

```python
from melo.datasets import load_rpsfw

rpsfw = load_rpsfw()
m1 = MELOModel(k=1).fit(data=rpsfw)
m2 = MELOModel(k=2).fit(data=rpsfw)
m1.log_loss, m2.log_loss
# (0.5236182269171975, 0.19591608450341846)

names = ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]
m2.prediction_matrix(names, decimals=3)
# array([[0.5  , 0.999, 0.999, 1.   , 0.001],
#        [0.001, 0.5  , 0.999, 0.   , 0.998],
#        [0.001, 0.001, 0.5  , 1.   , 0.999],
#        [0.   , 1.   , 0.   , 0.5  , 1.   ],
#        [0.999, 0.002, 0.001, 0.   , 0.5  ]])
```

```mermaid
flowchart LR
    FIRE(("<span style='display:inline-block;width:9ch;text-align:center'>FIRE</span>"))
    PAPER(("<span style='display:inline-block;width:9ch;text-align:center'>PAPER</span>"))
    ROCK(("<span style='display:inline-block;width:9ch;text-align:center'>ROCK</span>"))
    SCISSORS(("<span style='display:inline-block;width:9ch;text-align:center'>SCISSORS</span>"))
    WATER(("<span style='display:inline-block;width:9ch;text-align:center'>WATER</span>"))
    PAPER --> ROCK
    ROCK --> SCISSORS
    SCISSORS --> PAPER
    FIRE --> ROCK
    FIRE --> PAPER
    FIRE --> SCISSORS
    PAPER --> WATER
    ROCK --> WATER
    SCISSORS --> WATER
    WATER --> FIRE
    classDef cycle fill:#e8f4ff,stroke:#1f77b4,stroke-width:2px
    classDef special fill:#fff2cc,stroke:#d62728,stroke-width:2px
    class PAPER,ROCK,SCISSORS cycle
    class FIRE,WATER special
```

### Initialising C from data

The paper defines `C` through the Schur decomposition of the cyclic part of
the empirical logit matrix but does not prescribe a random initialisation.
The package provides the paper's Hodge-then-Schur recipe:

```python
from melo import estimate_c_from_data

init = estimate_c_from_data(rpsfw, k=2)
init.c_matrix        # n x 2k array
init.ratings         # zero-sum rating estimates
init.required_k      # 2

warm = MELOModel(k=2).fit(
    data=rpsfw,
    initial_c_matrix=init.c_matrix,
    initial_ratings=init.to_records(),
)
```

On RPSFW this reaches near-perfect predictions after far fewer matches than
random C initialisation; see
[the C-initialisation study](docs/07_c_initialisation.md).

---

## A tour of the module

### Rating and predicting (openskill/bscores-shaped API)

```python
from melo import MELOModel

model = MELOModel(k=1, eta_1=16.0, eta_2=0.25, seed=42)
model.rate([["Geelong"], ["Carlton"]], at="2021-03-18")
model.rate_result("Carlton", "Essendon", at="2021-03-25")
model.add_matches(
    home=["Geelong", "Essendon"],
    away=["Essendon", "Geelong"],
    outcome=[1.0, 0.0],
    times=["2021-04-01", "2021-04-08"],
)

model.rating("Geelong")             # Rating(name='Geelong', rating=..., matches=2)
model.leaderboard(top=5)            # best-first list[Rating]
model.predict_win([["Geelong"], ["Carlton"], ["Essendon"]])
model.predict_rank([["Geelong"], ["Carlton"], ["Essendon"]])
model.advantage_matrix              # C Omega C'
model.save("model.json")            # persist full state (JSON); load_model(...)
```

`MELOModel` also supports optional C regularisation with `c_decay` and
`max_c_norm` for noisy data, plus `walk_forward` / `compare_models` helpers for
back-testing and paired model comparisons.

`Rating` carries `.name`, `.rating` (aliases `.score`, `.mu`), `.matches`,
`.wins`, `.draws`, `.losses`, `.lag`, `.rank`, `.ordinal()` and — for mELO —
`.c_vector`.

Bulk fitting is causal and online, matching the paper: the model predicts each
match from the current state before updating on it.

```python
from melo import EloModel, MELOModel
from melo.datasets import load_afl

afl = load_afl(as_frame=False)       # 3,533 AFL matches, 2009-06-19 to 2026-08-02
elo = EloModel(eta=44.5, player1_advantage=48.4).fit(
    afl.home_team, afl.away_team, afl.outcome, afl.date
)
melo = MELOModel(k=1, eta_1=44.0, eta_2=0.143, player1_advantage=49.4, seed=1337).fit(
    afl.home_team, afl.away_team, afl.outcome, afl.date
)
elo.log_loss, melo.log_loss, melo.predictions[:3]
```

### Decomposition and estimation

```python
from melo import hodge_decomposition, schur_decomposition
from melo import estimate_advantage_matrix, estimate_c_matrix
from melo.datasets import load_rps

A = estimate_advantage_matrix(load_rps())   # empirical logit matrix (skew-symmetric)
h = hodge_decomposition(A)                 # transitive + cyclic components
s = schur_decomposition(A)                 # A = q @ lambda_matrix @ q.T
C = estimate_c_matrix(A, k=1)              # optimal C with C Omega C' = A
```

For warm-starting a model, use `estimate_c_from_data(data, k)` and
`orthogonality_diagnostics(c_matrix, ratings)`.

### Tuning, evaluation and simulation

```python
from melo import evaluate, fit_model, optimize_hyperparameters
from melo.datasets import load_rpsfw

result = optimize_hyperparameters(
    load_rpsfw().head(200), model="melo", initial=[16.0, 0.2, 0.0],
    bounds=[(1, 80), (0.01, 1), (-20, 20)],
    base_params={"k": 2, "seed": 0},
)
best = fit_model(load_rpsfw(), model="melo", **result.params)
evaluate(best.outcomes, best.predictions)
```

`melo.simulation` studies the effect of outcome flips `kappa` on Brier error
against the true probability matrix, and `melo.nash` implements the paper's
max-entropy Nash averaging.

### Plots and CLI

```python
from melo.plotting import (
    plot_ratings, plot_c_vectors, plot_advantage_matrix, plot_prediction_matrix,
    plot_dominance_graph, plot_schur_geometry, plot_melo_geometry,
    plot_noise_surface, plot_calibration,
)
```

```bash
melo info
melo rate --data rps --model melo --k 1 --top 10
melo predict --data rps --model melo --k 1 --pair PAPER ROCK
melo tune --data rpsfw --k 2
```

---

## Documentation

1. [Introduction](docs/01_introduction.md) — non-transitive ratings on
   rock-paper-scissors, rock-paper-scissors-Spock-lizard and
   rock-paper-scissors-fire-water, with the Schur/signed-area geometry.
2. [Application to AFL](docs/02_afl.md) — the 2009–2026 AFL archive,
   chronological tuning on 2019–2022, held-out test on 2023–2026.
3. [Impact of outcome noise](docs/03_noise.md) — Brier-error surfaces over
   learning rates and the signal-to-noise study.
4. [Tutorial](docs/04_tutorial.md) — end-to-end API tour, recipes and gotchas.
5. [Performance and profiling](docs/05_performance.md) — benchmarks, cProfile
   hotspots and complexity.
6. [API reference](docs/06_api_reference.md) — models, helpers, modules and CLI.
7. [C-matrix initialisation](docs/07_c_initialisation.md) — what the paper
   says, what it does not, helpers and an empirical convergence study.

The rendered documentation is published at
**<https://dclaz.github.io/python-melo/>**.  To preview it locally:

```bash
pip install -e ".[docs]"
mkdocs serve
```

Figures live in [docs/images](docs/images) and are regenerated deterministically
by `python examples/generate_docs_assets.py`.

Runnable examples live in [examples](examples): the RPS/RPSFW walkthroughs,
AFL tuning with `k=1`/`k=2`, noise simulation, C initialisation and
regularisation, streaming fixtures, model comparison, and a Jupyter
`quickstart.ipynb`.

---

## Reproducibility

* Random C-matrix initialisation defaults to `seed=0`; pass `seed=None` for a
  fresh draw.  Data-driven initialisation is available through
  `estimate_c_from_data`.
* The update loop follows the paper's online rule.  Equal timestamps are
  processed in input order; rating history takes one snapshot per unique time.
* Bundled datasets ship under `src/melo/data/`: RPS, unordered RPS, RPSSL,
  RPSFW and 3,533 AFL matches from 2009 to 2026.

## Citation

> Balduzzi, D., Tuyls, K., Perolat, J. & Graepel, T. (2018).
> *Re-evaluating Evaluation.* Advances in Neural Information Processing Systems
> 31 (NeurIPS 2018). https://arxiv.org/abs/1806.02643

## License

GPL-3.0-or-later.
