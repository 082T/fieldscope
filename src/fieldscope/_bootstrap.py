"""Pure-Python bootstrap confidence intervals for metric aggregation.

The project keeps numpy out of the required dependency surface — metric
computation is pure-stdlib so :mod:`fieldscope` installs cleanly on
constrained environments. Bootstrap resampling over the sample sizes
fieldscope targets (n ≤ 1000 sessions) runs in well under a second in
pure Python.

Two methods are supported:

- ``"percentile"`` (default) — the raw ``(1-confidence)/2`` and
  ``1-(1-confidence)/2`` percentiles of the bootstrap distribution.
  Simple and well-behaved near the centre of a symmetric sampling
  distribution; may under-cover when the estimator is skewed or biased.
- ``"bca"`` — bias-corrected and accelerated bootstrap (Efron, 1987).
  Shifts the percentile positions by a bias-correction ``z0`` and a
  jackknife-based acceleration ``a`` so the interval respects
  distributional skew and finite-sample bias of the statistic. BCa is
  the default recommendation in most modern bootstrap references and
  is what you want for a paper-grade field-vs-synthetic comparison.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from statistics import NormalDist
from typing import Literal

BootstrapMethod = Literal["percentile", "bca"]

_MIN_CONFIDENCE: float = 0.0
_MAX_CONFIDENCE: float = 1.0
_NORMAL = NormalDist()


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_samples: int = 1000,
    random_seed: int | None = None,
    method: BootstrapMethod = "percentile",
) -> tuple[float, float]:
    """Return a two-sided bootstrap CI for the sample mean.

    Resamples ``values`` with replacement ``n_samples`` times, computes
    the mean of each resample, and returns the ``(1-confidence)/2`` and
    ``1-(1-confidence)/2`` percentiles (``method="percentile"``) or
    bias-corrected and accelerated bounds (``method="bca"``).

    Parameters
    ----------
    values : Sequence[float]
        Observed sample.
    confidence : float, optional
        Two-sided confidence level in ``(0, 1)``. Defaults to ``0.95``.
    n_samples : int, optional
        Bootstrap replicate count. Defaults to ``1000``; raise for
        narrower intervals at linear cost.
    random_seed : int, optional
        Seed for :class:`random.Random`. ``None`` uses system entropy;
        pass an int for reproducible CIs.
    method : {"percentile", "bca"}, optional
        CI method. ``"percentile"`` (default) returns the raw
        bootstrap percentiles. ``"bca"`` applies Efron's
        bias-corrected and accelerated correction, which is recommended
        for field-vs-synthetic comparisons where the metric sampling
        distribution may be skewed or biased at small ``n``.

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` bounds. Both equal ``0.0`` on empty input,
        and both equal the sole observation when ``len(values) == 1``.
        For ``method="bca"``, the interval falls back to the percentile
        bounds when the acceleration or bias-correction is undefined
        (e.g. constant sample, or every bootstrap mean equals the
        observed mean).

    Raises
    ------
    ValueError
        If ``confidence`` is not in ``(0, 1)``, ``n_samples < 1``, or
        ``method`` is unrecognized.

    Examples
    --------
    >>> bootstrap_mean_ci([1.0, 1.0, 1.0], random_seed=0)
    (1.0, 1.0)
    >>> lo, hi = bootstrap_mean_ci(list(range(100)), random_seed=0)
    >>> lo < 49.5 < hi
    True
    >>> bootstrap_mean_ci([1.0, 1.0, 1.0], random_seed=0, method="bca")
    (1.0, 1.0)
    """
    if not _MIN_CONFIDENCE < confidence < _MAX_CONFIDENCE:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")
    if method not in ("percentile", "bca"):
        raise ValueError(f"method must be 'percentile' or 'bca', got {method!r}.")

    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(values[0])
        return (v, v)

    values_list = [float(v) for v in values]
    rng = random.Random(random_seed)
    means: list[float] = []
    for _ in range(n_samples):
        total = 0.0
        for _ in range(n):
            total += rng.choice(values_list)
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    low_q, high_q = alpha, 1.0 - alpha

    if method == "bca":
        sample_mean = sum(values_list) / n
        bca = _bca_adjusted_quantiles(means, values_list, sample_mean, low_q, high_q)
        if bca is not None:
            low_q, high_q = bca
    return (_percentile(means, low_q), _percentile(means, high_q))


def _bca_adjusted_quantiles(
    sorted_means: list[float],
    values: list[float],
    sample_mean: float,
    low_q: float,
    high_q: float,
) -> tuple[float, float] | None:
    """Return BCa-adjusted bootstrap quantiles, or ``None`` to fall back.

    Implements Efron's bias-corrected and accelerated (BCa) bootstrap:

    - ``z0 = Phi_inv(fraction of bootstrap means strictly below the
      observed sample mean)`` -- a bias correction on the standard
      normal scale.
    - ``a = sum((jack_mean - jack_i)**3) / (6 * (sum((jack_mean - jack_i)**2))**1.5)``
      over the ``n`` leave-one-out jackknife mean estimates -- a
      skewness correction.

    The adjusted lower and upper quantiles are then::

        alpha_adj = Phi(z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha)))

    Degenerate cases (``z0`` undefined when no replicates fall below
    the observed, ``a`` undefined when all jackknife means coincide,
    or adjusted alpha outside ``(0, 1)``) return ``None`` so the
    caller falls back to the plain percentile bounds. The convention
    in Efron & Tibshirani (1993, section 14.3) is to report the
    percentile interval in those degenerate cases rather than
    fabricate an adjustment that is not supported by the data.
    """
    n_bootstrap = len(sorted_means)
    below = sum(1 for m in sorted_means if m < sample_mean)
    if below == 0 or below == n_bootstrap:
        # No bias-correction is defined: every replicate is on one
        # side of the observed statistic (constant or near-constant
        # sample). Percentile fallback is honest. This branch also
        # subsumes the "all jackknife deviations zero" degeneracy —
        # a constant sample is the only case producing it, and the
        # bootstrap distribution for a constant sample sits entirely
        # at the observed mean, so ``below == 0`` catches it first.
        return None
    z0 = _NORMAL.inv_cdf(below / n_bootstrap)

    n = len(values)
    total = sum(values)
    jack_means = [(total - x) / (n - 1) for x in values]
    jack_mean = sum(jack_means) / n
    deviations = [jack_mean - jm for jm in jack_means]
    num = sum(d**3 for d in deviations)
    den = sum(d * d for d in deviations)
    try:
        a = num / (6.0 * (den**1.5))
        z_low = _NORMAL.inv_cdf(low_q)
        z_high = _NORMAL.inv_cdf(high_q)
        low_adj = _NORMAL.cdf(z0 + (z0 + z_low) / (1.0 - a * (z0 + z_low)))
        high_adj = _NORMAL.cdf(z0 + (z0 + z_high) / (1.0 - a * (z0 + z_high)))
    except (ValueError, ZeroDivisionError):
        # Numerically degenerate — the adjustment denominator landed
        # on zero, or an inv_cdf saw an out-of-range probability.
        # Fall back to raw percentile rather than fabricate bounds.
        return None
    if not (0.0 < low_adj < 1.0 and 0.0 < high_adj < 1.0):
        return None
    return (low_adj, high_adj)


def _percentile(sorted_values: list[float], q: float) -> float:
    """Return the q-th percentile of ``sorted_values`` via linear interpolation.

    Matches numpy's default and R's type-7 quantile definition: at
    fractional position ``q * (n - 1)``, interpolate linearly between
    the two bracketing samples. Avoids the floor-rounding bias that
    the prior ``int(q * n)`` indexing introduced — both bounds were
    rounded in, yielding slightly optimistic (narrower) CIs at modest
    sample sizes.
    """
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    position = q * (n - 1)
    lower = int(position)
    upper = min(lower + 1, n - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


__all__ = ["BootstrapMethod", "bootstrap_mean_ci"]
