
<table border="0">
  <tr>
    <td>
      <img src="Logo.png" width="950" valign="middle">
    </td>
    <td>
      <h1>QBayMic — Quantum Bayesian Microbiome</h1>
      <h3>Tung Dang, Artem Lysenko, and Tatsuhiko Tsunoda (2026). bioRxiv, 2026-09-18. doi: https://doi.org/10.64898/2026.09.14.751634</h3>
    </td>
  </tr>
</table>

## The workflow of QBayMic

<img src="QBayMic_method.png" width="1000" height="800">

# QBayMic — Quantum Bayesian clustering of microbiome count data

QBayMic fits a **Dirichlet–multinomial mixture with stochastic variable
selection** (DMM-SVVS) to microbiome count data with a **quantum E-step**. A
barrier diagnostic, the *signal fraction* **σ**, predicts *before* clustering
whether the quantum E-step provides an advantage.

The three engines share one variational objective and one scikit-learn-style
interface — they differ only in how the E-step responsibilities are computed.

| method       | E-step                                        | type                |
|--------------|-----------------------------------------------|---------------------|
| `ed`         | exact quantum Gibbs E-step (diagonalisation)  | quantum (exact)     |
| `varqite`    | variational imaginary-time evolution          | quantum (circuit)   |
| `vqt`        | variational quantum thermalizer               | quantum (circuit)   |

`ed` is the exact reference; `varqite` and `vqt` prepare the Gibbs state with a
variational circuit and are the deployable (NISQ) path.

## Install

```bash
git clone <this-repo> && cd QBayMic-main
pip install -r requirements.txt
```

The exact engine (`ed`) needs NumPy/SciPy/scikit-learn; the circuit engines
(`varqite`, `vqt`) additionally use JAX and PennyLane (CPU builds are
sufficient — **no GPU required**).

## Quickstart

```python
from qbaymic import QBayMic, make_counts, signal_fraction, regime
from sklearn.metrics import adjusted_rand_score

# Synthetic microbiome counts in the advantage band (σ ≈ 0.29)
X, y = make_counts(n_samples=400, n_taxa=5000, n_clusters=3,
                   separation=0.2, zero_inflation=0.80, seed=0)

# The recoverability diagnostic — no clustering run needed
sig = signal_fraction(N=400, S=5000, K=3, separation=0.2, zero_inflation=0.80)
print(sig["sigma"], regime(sig["sigma"]))          # ≈ 0.29, "advantage band"

# Fit a quantum E-step (vqt) and score it
model = QBayMic(method="vqt", K_max=4, random_state=0).fit(X)
print(model.K_, adjusted_rand_score(y, model.labels_))
```

`X` is an integer count matrix of shape `(n_samples, n_taxa)`. `K_max`
over-specifies the number of clusters; the effective `K` is inferred by pruning.

## The signal fraction σ

σ = B_signal / B ∈ [0, 1] orders clustering **difficulty**, where `B` is the
between-cluster barrier height and `B_signal` is the part due to genuine
separation (rather than finite-sample noise). It predicts the regime:

| σ            | regime            | behaviour                                    |
|--------------|-------------------|----------------------------------------------|
| ≲ 0.20       | unrecoverable     | no method succeeds                           |
| ≈ 0.25–0.45  | **advantage band**| the quantum E-step separates from classical VB |
| ≳ 0.45       | signal-dominated  | all methods succeed (small quantum margin)   |

- `signal_fraction(...)` — **exact** σ for a synthetic configuration.
- `signal_fraction_estimate(X, labels)` — σ **estimated from real data** and a
  (possibly approximate) partition, by debiasing the empirical barrier with a
  within-group split-half sampling null. Use a fast partition (k-means on
  relative abundances) when true labels are unknown.

## Examples

```bash
python examples/01_quickstart.py        # data → σ → fit → ARI
python examples/02_ed_vqt_varqite.py    # the three quantum engines on one instance
python examples/03_sigma_diagnostic.py  # σ on real (unlabelled) data
```

## Tests

```bash
python -m pytest tests/          # or: python tests/test_smoke.py
```

The smoke tests fit every method on a tiny instance and exercise the σ
diagnostic on both paths; they run in well under a minute.

## Choosing hyperparameters

`QBayMic(...)` ships with the paper's shared reference configuration (prior,
annealing schedule, ansatz depth and optimisation budget). Override any of them
as keyword arguments to `QBayMic(...)`.

**These defaults were tuned for the exact (`ed`) engine with its cyclic-shift
driver.** They are a reasonable starting point for any engine/mixer, but they
are not optimal for all of them — in particular, running `ed` with
`mixer="transverse_field"`, or switching engine, reuses a configuration that was
not tuned for that choice, and can underperform for that reason alone rather
than because the driver is weaker.

**When you have ground-truth labels (synthetic data, or a real dataset with a
trusted partition), tune per engine/mixer with `qbaymic.tune`** — it runs the
paper's random search over the clustering-relevant hyperparameters and returns
the configuration with the highest ARI:

```python
from qbaymic import QBayMic, make_counts, tune

X, y = make_counts(separation=0.3, seed=0)

best = tune(X, y, method="ed", mixer="transverse_field",
            K_max=4, n_trials=30, random_state=0)
print(best["ari"], best["params"])

# refit the winning configuration
model = QBayMic(method="ed", mixer="transverse_field", K_max=4,
                **best["params"]).fit(X)
```

Tune each engine and mixer on its own; a fair best-vs-best comparison gives each
its own search. Use a small `max_iter`/`n_steps` during the search and refit the
winner at full budget.

## Repository layout

```
qbaymic/
  __init__.py        public API
  models.py          the unified QBayMic estimator (thin wrappers)
  barrier.py         the σ diagnostic (synthetic + real-data paths)
  data.py            the synthetic count generator
  tune.py            random-search hyperparameter tuning (needs labels)
  _engines/          the validated quantum-engine implementations
examples/            runnable scripts
tests/               CI smoke tests
```

The modules under `qbaymic/_engines/` are the exact quantum E-step
implementations used in the paper; the top-level package wraps them behind a
clean, documented API.

See `LICENSE`.
