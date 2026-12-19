"""Pure-Python bootstrap confidence intervals for metric aggregation.

The project keeps numpy out of the required dependency surface — metric
computation is pure-stdlib so :mod:`fieldscope` installs cleanly on
constrained environments. Bootstrap resampling over the sample sizes
fieldscope targets (n ≤ 1000 sessions) runs in well under a second in
pure Python.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

_MIN_CONFIDENCE: float = 0.0
_MAX_CONFIDENCE: float = 1.0


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_samples: int = 1000,
    random_seed: int | None = None,
) -> tuple[float, float]:
    """Return a two-sided percentile bootstrap CI for the sample mean.

    Resamples ``values`` with replacement ``n_samples`` times, computes
    the mean of each resample, and returns the ``(1-confidence)/2`` and
    ``1-(1-confidence)/2`` percentiles.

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

    Returns
    -------
    tuple[float, float]
        ``(lower, upper)`` bounds. Both equal ``0.0`` on empty input,
        and both equal the sole observation when ``len(values) == 1``.

    Raises
    ------
    ValueError
        If ``confidence`` is not in ``(0, 1)`` or ``n_samples < 1``.

    Examples
    --------
    >>> bootstrap_mean_ci([1.0, 1.0, 1.0], random_seed=0)
    (1.0, 1.0)
    >>> lo, hi = bootstrap_mean_ci(list(range(100)), random_seed=0)
    >>> lo < 49.5 < hi
    True
    """
    if not _MIN_CONFIDENCE < confidence < _MAX_CONFIDENCE:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = float(values[0])
        return (v, v)

    rng = random.Random(random_seed)
    values_list = [float(v) for v in values]
    means: list[float] = []
    for _ in range(n_samples):
        total = 0.0
        for _ in range(n):
            total += rng.choice(values_list)
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    return (_percentile(means, alpha), _percentile(means, 1.0 - alpha))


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


__all__ = ["bootstrap_mean_ci"]
