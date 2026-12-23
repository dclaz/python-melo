# Impact of noisy or probabilistic outcomes in mELO models

For the [AFL data](02_afl.md), mELO and Elo are close, and mELO with the paper
defaults overfits badly.  One explanation is that outcomes are noisy: two
teams can meet twice in similar conditions and produce very different results.
In this study the agents' underlying abilities never change, but outcomes are
flipped with probability `kappa` (the Bit Error Rate).

## The noisy rock-paper-scissors-fire-water game

The deterministic game is shown below; an arrow `i -> j` means `i` beats `j`
with probability 1.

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

For bit-error rate `kappa in [0, 0.5)` the true success probabilities become

$$
p^*_{ij} =
\begin{cases}
1 - \kappa & \text{if } p_{ij}=1,\\
\kappa & \text{if } p_{ij}=0,\\
0.5 & \text{if } i=j.
\end{cases}
$$

Equivalently every deterministic edge flips with probability `kappa`, and
`p^*_{ji} = 1 - p^*_{ij}`.  The signal-to-noise ratio is

$$
\mathrm{SNR} = \frac{|0.5-\kappa|}{\sqrt{\kappa(1-\kappa)}}.
$$

`kappa = 0` is a noiseless signal (infinite SNR); `kappa = 0.5` is a coin flip
(SNR 0).

```python
from melo import signal_to_noise_ratio

round(signal_to_noise_ratio(0.1), 3)   # 1.333
round(signal_to_noise_ratio(0.5), 3)   # 0.0
```

The package generates noisy data and the 25-pair test set whose `outcome`
column holds the *true* probability `p*`:

```python
from melo.simulation import simulate_rpsfw, rpsfw_test_data

data = simulate_rpsfw(n=1000, kappa=0.1, seed=231)
test = rpsfw_test_data(kappa=0.1)
```

For each fit we evaluate the Brier error against the truth:

$$
\mathcal B_{\kappa,n} = \frac{1}{|\mathcal T|}
\sum_{(i,j)\in\mathcal T} \left(p^*_{ij} - \hat p_{ij}\right)^2,
$$

where `T` is the set of 25 ordered pairs.

## Brier-score surfaces over the learning rates

mELO's performance is very sensitive to the two learning rates `eta_1`
(ratings) and `eta_2` (C matrix), and the error surface is not smooth when C is
randomly initialised.



![Brier surface kappa=0.05](images/noise_surface_k005.png)

![Brier surface kappa=0.20](images/noise_surface_k020.png)



At low noise (`kappa = 0.05`, left), the best Brier score on our 12x12 grid is
about **0.0009**.  The surface is ridged and sensitive to the random
initialisation: an earlier 10x10 grid landed at a different corner with a
similar score (~0.0010), so read these plots for sensitivity rather than as a
precise optimum.  At higher noise (`kappa = 0.20`, right), the best score
degrades and the optimum shifts toward smaller learning rates: a large `eta_2`
chases flipped outcomes and learns spurious cycles.

```python
import numpy as np
from melo.simulation import brier_surface

data = simulate_rpsfw(1000, 0.20, seed=231)
test = rpsfw_test_data(0.20)
eta_1 = np.linspace(5, 35, 12)
eta_2 = np.linspace(0.02, 0.8, 12)
surface = brier_surface(data, test, eta_1, eta_2, k=2, seed=0)
surface.shape, round(float(surface.min()), 4)
```

Re-running the whole grid with the *same* `seed` fixes the C initialisation, so
differences between cells reflect the learning rates rather than the random
starting point.  `brier_surface(..., seed=...)` does this by default.

## Brier error vs noise level and sample size

Using `eta_1=16`, `eta_2=0.25`, `k=2` and averaging three replications:



![Brier score vs kappa](images/noise_brier_curve.png)



| `kappa` \ `n` | 250 | 500 | 1000 | 2000 |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | 0.0034 | 0.0001 | 0.0015 | 0.0008 |
| 0.05 | 0.0080 | 0.0065 | 0.0045 | 0.0048 |
| 0.10 | 0.0122 | 0.0055 | 0.0090 | 0.0155 |
| 0.20 | 0.0165 | 0.0163 | 0.0168 | 0.0131 |
| 0.30 | 0.0235 | 0.0110 | 0.0184 | 0.0176 |
| 0.40 | 0.0069 | 0.0091 | 0.0134 | 0.0070 |

Two cautions when reading this table:

* More data helps at low noise, but a fixed `eta_2` is not optimal across noise
  levels; the table mixes a hyperparameter tuning problem with a sample-size
  question.
* As `kappa -> 0.5` the true probabilities approach 0.5, so the Brier score
  against `p*` becomes small even for a useless 0.5 predictor.  At high noise
  one should also check log-loss and the irreducible noise floor.

```python
from melo import noise_brier_curve

result = noise_brier_curve(
    [0.01, 0.05, 0.10, 0.20, 0.30, 0.40],
    [250, 500, 1000, 2000],
    k=2, eta_1=16.0, eta_2=0.25, replications=3, seed=231,
)
result.to_frame().head()
```

## Conclusion

mELO can recover non-transitive probabilistic interactions accurately in a
stationary, clean environment — with `k=2`, the 25-pair prediction matrix is
essentially perfect at `kappa = 0`.  As outcomes become noisy, performance
depends strongly on the C learning rate and random initialisation.  Practical
lessons:

* initialise C from the empirical decomposition
  (`estimate_c_from_data`, see [07_c_initialisation.md](07_c_initialisation.md));
* regularise / constrain C (or keep `eta_2` small) in noisy environments;
* tune `eta_2` on held-out data and beware overfitting noise;
* prefer smaller `eta_2` when the environment is noisy or non-stationary.
