# Introduction to mELO ratings

**mELO** (multidimensional Elo) is the rating system proposed by
[Balduzzi et al. (2018)](https://arxiv.org/abs/1806.02643) for evaluating
agents in games with **cyclic**, **non-transitive** interactions.

Balduzzi et al. proposed that an evaluation method should have three
properties:

* **P1. Invariant** — adding redundant copies of an agent or task to the data
  should make no difference.
* **P2. Continuous** — the evaluation should be robust to small changes in the
  data.
* **P3. Interpretable** — the procedure should agree with intuition in basic
  cases.

Typical pairwise methods such as Elo or Glicko bake in **transitivity** (one
scalar ability per player), violate **P1** when copies are added, and fail on
cyclic games: in rock-paper-scissors every throw gets the same Elo rating and
every prediction is 0.5.  mELO adds an interaction vector per player that
captures the cyclic part of the win-loss matrix.

The package uses zero-centred ratings by default (`initial_rating=0`), Elo
`eta=16` and mELO `eta_1=16`, `eta_2=1`, matching the paper's recommendations.

## Evaluating agents with non-transitive interactions

### Rock-paper-scissors

The direction of the arrows below gives the winner of each pair.

```mermaid
flowchart LR
    PAPER(("<span style='display:inline-block;width:9ch;text-align:center'>PAPER</span>"))
    ROCK(("<span style='display:inline-block;width:9ch;text-align:center'>ROCK</span>"))
    SCISSORS(("<span style='display:inline-block;width:9ch;text-align:center'>SCISSORS</span>"))
    PAPER --> ROCK
    ROCK --> SCISSORS
    SCISSORS --> PAPER
```

```python
from melo.datasets import load_rps

rps = load_rps()
print(rps.head().to_string(index=False))
```

```text
 time_index throw_1  throw_2  outcome
          1   PAPER     ROCK      1.0
          2    ROCK SCISSORS      1.0
          3 SCISSORS    PAPER      1.0
          4    ROCK    PAPER      0.0
          5 SCISSORS     ROCK      0.0
```

There are 120 matches.  The second and third columns give the throws chosen;
`outcome` is from `throw_1`'s point of view (1 win, 0 loss, 0.5 draw).

### Elo model

Elo predicts the probability that player `i` beats player `j` as

$$
\hat p_{ij} = \sigma\!\left(\alpha (r_i + \gamma_i - r_j)\right),
\qquad \alpha = \frac{\log 10}{400},
$$

where `r_i` is player `i`'s rating, `gamma_i` is the first-player / home
advantage, and after a match at time `t` the rating moves by

$$
r_i^{t+1} = r_i^t + \eta\,\delta_{ij}, \qquad
\delta_{ij} = y_{ij} - \hat p_{ij},
$$

with outcome `y in {0, 0.5, 1}` and `eta=16` by default.

```python
from melo import EloModel

elo = EloModel().fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index)
print(elo)
# EloModel(players=3, matches=120, eta=16)

elo.to_frame().round(1)
```
```text
   player  rating  matches  wins  draws  losses  lag
SCISSORS     2.6       80  40.0    0.0    40.0    0
    ROCK     2.6       80  40.0    0.0    40.0    1
   PAPER    -5.1       80  40.0    0.0    40.0    0
```

Predictions are made with the final fitted ratings:

```python
head = rps.head(6)
elo.predict_proba(head.throw_1, head.throw_2).round(3)
# array([0.489, 0.5  , 0.511, 0.511, 0.5  , 0.489])
```

Elo's predictions are poor: all near 0.5, despite the throws forming a perfect
cycle.  Its rating histories bounce around zero as each throw repeatedly beats
one opponent and loses to the other.



![Elo ratings for rock-paper-scissors](images/rps_elo_ratings.png)



Because a single parameter per agent describes ability, Elo assumes relative
abilities are transitive.  That assumption is incompatible with this game.

### mELO model

mELO predicts

$$
\hat p_{ij} = \sigma\!\left(
\alpha\left(r_i + \gamma_i - r_j + \mathbf c_i \Omega \mathbf c_j^\top\right)
\right),
$$

where `Omega` is the `2k x 2k` matrix

$$
\Omega_{2k} = \sum_{b=1}^{k}
  \left(\mathbf e_{2b-1}\mathbf e_{2b}^\top
      - \mathbf e_{2b}\mathbf e_{2b-1}^\top\right).
$$

`C` is an `n x 2k` matrix whose row `c_i` encodes player `i`'s non-transitive
tendencies.  `c_i Omega c_j'` is the sum of signed parallelogram areas between
the coordinate pairs of `c_i` and `c_j`.  Larger `k` gives capacity for more
complex intransitivity.  Online updates are gradient steps:

$$
r_i^{t+1} = r_i^t + \eta_1 \delta_{ij},
\qquad
\mathbf c_i^{t+1} = \mathbf c_i^t + \eta_2 \delta_{ij} (\Omega \mathbf c_j^t),
$$

with the corresponding opposite updates for `j` (the 2-D case is the paper's
Appendix E update).

```python
from melo import MELOModel

melo = MELOModel(k=1).fit(
    rps.throw_1, rps.throw_2, rps.outcome, rps.time_index
)
print(melo)
# MELOModel(k=1, players=3, matches=120, eta_1=16, eta_2=1)

melo.to_frame().round(1)
```
```text
   player  rating  matches  wins  draws  losses  lag  c_1   c_2
   PAPER     5.5       80  40.0    0.0    40.0    0 -27.4  23.2
SCISSORS    -1.7       80  40.0    0.0    40.0    0  34.3  13.1
    ROCK    -3.8       80  40.0    0.0    40.0    1  -6.4 -36.0
```

Final-model predictions on the first six matches:

```python
melo.predict_proba(head.throw_1, head.throw_2).round(3)
# array([0.999, 0.999, 0.999, 0.001, 0.001, 0.001])
```

The pairwise prediction matrix (rows beat columns) is:

```python
melo.prediction_matrix(["PAPER", "ROCK", "SCISSORS"], decimals=3)
# array([[0.5  , 0.999, 0.001],
#        [0.001, 0.5  , 0.999],
#        [0.999, 0.001, 0.5  ]])
```



![mELO pairwise prediction matrix](images/rps_prediction_matrix.png)



The ratings themselves need not be equal even in a symmetric cycle; what
matters for prediction is the **advantage matrix**

$$
\mathbf A = \mathbf C \Omega \mathbf C^\top,
\qquad A_{ij} = \mathbf c_i \Omega \mathbf c_j^\top,
$$

which gives the non-transitive advantage of player `i` over player `j`:

```python
melo.advantage_matrix.round(1)
# array([[    0. ,  1134.5, -1155.7],
#        [-1134.5,     0. ,  1151.8],
#        [ 1155.7, -1151.8,     0. ]])
```



![Evolution of C vectors for RPS](images/rps_melo_c_vectors.png)



The C vectors converge quickly.  For any pair, `c_i Omega c_j'` is a signed
area in the 2-D `C` plane:



![mELO signed-area geometry](images/melo_geometry.png)



The paper's Schur decomposition explains the geometry: a transitive matrix's
Schur rows lie on a line, while a cyclic matrix's rows lie on a circle.  mELO's
blocks are exactly these 2-D signed-area spaces.



![Schur geometry: transitive vs cyclic](images/schur_geometry.png)



### Rock-paper-scissors-fire-water

Now add two throws: **fire** beats everything except **water**; **water**
loses to everything except **fire**.  The required intransitivity has rank 4,
so `k=2` is needed.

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

```python
from melo.datasets import load_rpsfw

rpsfw = load_rpsfw()
names = ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]

# k = 1 cannot capture both independent cycles
m1 = MELOModel(k=1).fit(data=rpsfw)
m1.log_loss                         # 0.5236182269171975
m1.prediction_matrix(names, decimals=3)
```

```text
              FIRE  PAPER   ROCK  SCISSORS  WATER
FIRE         0.500  1.000  0.999     0.997  0.017
PAPER        0.000  0.500  0.289     0.980  1.000
ROCK         0.001  0.711  0.500     0.913  0.983
SCISSORS     0.003  0.020  0.087     0.500  0.994
WATER        0.983  0.000  0.017     0.006  0.500
```

`k=1` is almost right on many pairs, but wrong where the two cycles interact:
paper should always beat rock (0.289), water should beat fire (0.983), and
several other deterministic edges are under-confident.

```python
m2 = MELOModel(k=2).fit(data=rpsfw)
m2.log_loss                         # 0.19591608450341846
m2.prediction_matrix(names, decimals=3)
```

```text
          FIRE  PAPER   ROCK  SCISSORS  WATER
FIRE     0.500  0.999  0.999       1.0  0.001
PAPER    0.001  0.500  0.999       0.0  0.998
ROCK     0.001  0.001  0.500       1.0  0.999
SCISSORS 0.000  1.000  0.000       0.5  1.000
WATER    0.999  0.002  0.001       0.0  0.500
```

`k=2` recovers every rule and its advantage matrix matches the expected graph:

```python
m2.advantage_submatrix(names).round(1)
```

```text
array([[    0. ,  1229. ,  1188.4,  1288.8, -1229.5],
       [-1229. ,     0. ,  1145.6, -1645. ,  1063.8],
       [-1188.4, -1145.6,     0. ,  1403.4,  1105.4],
       [-1288.8,  1645. , -1403.4,     0. ,  1691.6],
       [ 1229.5, -1063.8, -1105.4, -1691.6,     0. ]])
```



![C vectors for RPSFW k=2](images/rpsfw_k2_c_vectors.png)





![RPSFW advantage heatmap](images/rpsfw_k2_adv_heatmap.png)





![RPSFW k=2 prediction matrix](images/rpsfw_k2_prediction_matrix.png)



While plain Elo and mELO with `k=1` fail to capture
rock-paper-scissors-fire-water, mELO with `k=2` succeeds.

## Getting a head start: initialising C

Randomly initialising the C matrix is not required.  The paper derives C from
the Schur decomposition of the cyclic component of the empirical logit matrix;
`estimate_c_from_data` implements that recipe:

```python
from melo import estimate_c_from_data

init = estimate_c_from_data(rpsfw, k=2)
warm = MELOModel(k=2).fit(
    data=rpsfw,
    initial_c_matrix=init.c_matrix,
    initial_ratings=init.to_records(),
)
```

See [the C-initialisation study](07_c_initialisation.md) for results and
details.

## Other features

See the [tutorial](04_tutorial.md) and [API reference](06_api_reference.md)
for:

* `flip_outcomes` and the noise study in [03_noise.md](03_noise.md);
* `omega_matrix`, `estimate_advantage_matrix`, `estimate_c_matrix`,
  `estimate_c_from_data`, `hodge_decomposition`, `schur_decomposition`;
* `log_loss`, `brier_score`, `accuracy`, `evaluate`;
* `optimize_hyperparameters`, `grid_search`, `fit_model`;
* `plot_ratings`, `plot_c_vectors`, `plot_advantage_matrix`,
  `plot_dominance_graph`, `plot_prediction_matrix`, `plot_melo_geometry`,
  `plot_schur_geometry`;
* `maxent_nash`, the paper's invariant Nash averaging.
