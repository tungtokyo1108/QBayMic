"""
Random-search hyperparameter tuning for the quantum E-step engines.
===================================================================
When a labelled instance is available (synthetic data, or a real dataset with a
trusted partition), the shipped reference defaults are rarely optimal for a given
engine/mixer/difficulty. ``tune`` runs the same random search the paper uses:
sample the clustering-relevant hyperparameters, fit :class:`qbaymic.QBayMic` with
each sample, and keep the configuration with the highest adjusted Rand index
against the supplied labels.

The search space and fixed points mirror the paper's protocol:

    searched          distribution              default range
    ----------------  ------------------------  --------------------
    nu                log-uniform               (0.01, 2.0)
    selection_prior   uniform                   (0.05, 0.95)
    prune_threshold   log-uniform               (1e-4, 0.15)
    tau1              int-uniform               (30, 120)
    tau2 = tau1 + d   int-uniform (d)           (30, 150)

``beta0`` and ``s0`` are held at their reference values (30.0 / 1.0); ``K_max``
is held at the value you pass (it is an encoding choice, not a nuisance
parameter — see the over-specification appendix). Every method, mixer and K_max
is tuned on its own, which is the fair best-vs-best protocol: a configuration
tuned for one driver should not be reused for another.

Example
-------
>>> from qbaymic import QBayMic, make_counts
>>> from qbaymic.tune import tune
>>> X, y = make_counts(separation=0.3, seed=0)
>>> best = tune(X, y, method="ed", mixer="transverse_field",
...             K_max=4, n_trials=30, random_state=0)
>>> model = QBayMic(method="ed", mixer="transverse_field", K_max=4,
...                 **best["params"]).fit(X)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .models import QBayMic, METHODS

# Reference search ranges (paper protocol).
DEFAULT_NU_RANGE = (0.01, 2.0)                 # log-uniform
DEFAULT_SELECTION_PRIOR_RANGE = (0.05, 0.95)   # uniform
DEFAULT_PRUNE_THRESHOLD_RANGE = (1e-4, 0.15)   # log-uniform
DEFAULT_TAU1_RANGE = (30, 120)                 # int-uniform (quantum phase end)
DEFAULT_TAU2_DELTA_RANGE = (30, 150)           # int-uniform (tau2 = tau1 + delta)


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def tune(X, y, *, method="ed", mixer="transverse_field", K_max=4,
         n_trials=30, random_state=0,
         nu_range=DEFAULT_NU_RANGE,
         selection_prior_range=DEFAULT_SELECTION_PRIOR_RANGE,
         prune_threshold_range=DEFAULT_PRUNE_THRESHOLD_RANGE,
         tau1_range=DEFAULT_TAU1_RANGE,
         tau2_delta_range=DEFAULT_TAU2_DELTA_RANGE,
         max_iter=None, n_steps=None, verbose=0, **fit_kwargs):
    """Random-search the clustering hyperparameters against ground-truth labels.

    Parameters
    ----------
    X : ndarray (n_samples, n_taxa)
        Integer count matrix.
    y : array-like (n_samples,)
        Ground-truth cluster labels used to score each trial by ARI.
    method : {"ed", "varqite", "vqt"}
        Quantum E-step engine to tune.
    mixer : {"transverse_field", "cyclic_shift"}
        Mixing Hamiltonian; tuned independently per driver (fair comparison).
    K_max : int
        Truncation level; held fixed across trials (an encoding choice).
    n_trials : int
        Number of random configurations to evaluate.
    random_state : int
        Seed for both the sampler and each fit (fits use a fixed seed so trials
        differ only in the sampled hyperparameters).
    *_range : tuple
        Search ranges; see the module docstring for the sampling distribution.
    max_iter, n_steps : int, optional
        Optimisation budgets forwarded to the engine (use small values for a
        quick search, then refit the winner at full budget).
    verbose : int
        If >=1, print each trial's ARI.
    **fit_kwargs
        Extra keyword arguments forwarded verbatim to :class:`QBayMic`.

    Returns
    -------
    dict with keys:
        ``params``      best sampled hyperparameters (ready to splat into QBayMic)
        ``ari``         best ARI achieved
        ``all_results`` every trial record, sorted by ARI descending
    """
    method = str(method).lower()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    rng = np.random.default_rng(int(random_state))

    results = []
    for t in range(int(n_trials)):
        tau1 = int(rng.integers(tau1_range[0], tau1_range[1] + 1))
        tau2 = tau1 + int(rng.integers(tau2_delta_range[0],
                                       tau2_delta_range[1] + 1))
        params = dict(
            nu=_loguniform(rng, *nu_range),
            selection_prior=float(rng.uniform(*selection_prior_range)),
            prune_threshold=_loguniform(rng, *prune_threshold_range),
            tau1=tau1,
            tau2=tau2,
        )
        kw = dict(params)
        if max_iter is not None:
            kw["max_iter"] = int(max_iter)
        if n_steps is not None:
            kw["n_steps"] = int(n_steps)

        try:
            model = QBayMic(method=method, mixer=mixer, K_max=K_max,
                            random_state=int(random_state), verbose=0,
                            **kw, **fit_kwargs).fit(X)
            ari = float(adjusted_rand_score(y, model.labels_))
            K_ = int(model.K_)
        except Exception as e:                      # a bad sample should not kill the search
            ari, K_ = float("nan"), -1
            if verbose:
                print(f"  trial {t:3d}: FAILED ({e})")
        results.append({"params": params, "ari": ari, "K": K_})
        if verbose and ari == ari:                  # not NaN
            print(f"  trial {t:3d}: ARI={ari:.4f}  K={K_}  "
                  f"nu={params['nu']:.3f} sp={params['selection_prior']:.2f} "
                  f"pt={params['prune_threshold']:.4f} "
                  f"tau1={params['tau1']} tau2={params['tau2']}")

    results.sort(key=lambda r: (-1.0 if r["ari"] != r["ari"] else r["ari"]),
                 reverse=True)
    best = results[0]
    return {"params": best["params"], "ari": best["ari"],
            "all_results": results}
