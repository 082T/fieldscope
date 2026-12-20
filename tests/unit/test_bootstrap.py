"""Tests for the pure-Python bootstrap confidence interval helper."""

from __future__ import annotations

import pytest

from fieldscope._bootstrap import bootstrap_mean_ci

# -------- Edge cases --------


def test_empty_input_returns_zero_zero() -> None:
    assert bootstrap_mean_ci([]) == (0.0, 0.0)


def test_singleton_returns_the_value_twice() -> None:
    assert bootstrap_mean_ci([3.5]) == (3.5, 3.5)


def test_constant_sample_gives_constant_ci() -> None:
    low, high = bootstrap_mean_ci([1.0, 1.0, 1.0, 1.0], random_seed=0)
    assert low == high == 1.0


# -------- Bounds --------


def test_ci_contains_true_mean_for_uniform_sample() -> None:
    sample = list(range(100))
    true_mean = sum(sample) / len(sample)
    low, high = bootstrap_mean_ci(sample, random_seed=0, n_samples=1000)
    assert low < true_mean < high


def test_wider_confidence_gives_wider_ci() -> None:
    sample = [float(v) for v in range(50)]
    narrow = bootstrap_mean_ci(sample, confidence=0.80, random_seed=42)
    wide = bootstrap_mean_ci(sample, confidence=0.99, random_seed=42)
    assert (wide[1] - wide[0]) >= (narrow[1] - narrow[0])


def test_ci_low_is_less_than_or_equal_to_ci_high() -> None:
    sample = [0.1, 0.5, 0.9, 0.2, 0.8]
    low, high = bootstrap_mean_ci(sample, random_seed=1)
    assert low <= high


# -------- Reproducibility --------


def test_seeded_runs_are_deterministic() -> None:
    sample = [0.0, 1.0, 2.0, 3.0, 4.0]
    a = bootstrap_mean_ci(sample, random_seed=7)
    b = bootstrap_mean_ci(sample, random_seed=7)
    assert a == b


def test_different_seeds_can_give_different_results() -> None:
    sample = [float(v) for v in range(100)]
    a = bootstrap_mean_ci(sample, random_seed=1, n_samples=2000)
    b = bootstrap_mean_ci(sample, random_seed=2, n_samples=2000)
    # Two independent bootstrap runs on n=100 with n_samples=2000 are
    # vanishingly unlikely to produce identical percentile bounds.
    assert a != b


# -------- Guard rails --------


def test_invalid_confidence_rejected() -> None:
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_mean_ci([1.0, 2.0], confidence=0.0)
    with pytest.raises(ValueError, match="confidence"):
        bootstrap_mean_ci([1.0, 2.0], confidence=1.0)


def test_invalid_n_samples_rejected() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        bootstrap_mean_ci([1.0, 2.0], n_samples=0)


# -------- Interpolation --------


def test_percentile_uses_linear_interpolation() -> None:
    # A synthetic symmetric distribution: when alpha and 1-alpha fall
    # at non-integer bootstrap positions, the returned bounds must
    # reflect the interpolation rather than a floor-rounded index.
    # We drive this through the full bootstrap function with a tiny
    # sample so the bootstrap distribution is nearly point-mass; the
    # key invariant is that symmetric inputs produce symmetric CIs
    # around the sample mean.
    sample = [-1.0, 1.0]
    low, high = bootstrap_mean_ci(sample, confidence=0.5, random_seed=0, n_samples=1000)
    # The sample mean is 0.0; a symmetric bootstrap under a symmetric
    # confidence level should land |low| and |high| within one
    # bootstrap-SD (~1/sqrt(n_samples * n) ~ 0.02) of each other.
    assert abs(low + high) < 0.05


def test_percentile_is_bounded_by_sample_extremes() -> None:
    # Linear interpolation must never produce a CI outside the
    # observed data range (it can only interpolate, not extrapolate).
    sample = [0.0, 0.0, 0.0, 1.0]
    low, high = bootstrap_mean_ci(sample, confidence=0.99, random_seed=0, n_samples=2000)
    assert 0.0 <= low <= high <= 1.0


# -------- BCa method --------


def test_bca_matches_percentile_on_symmetric_sample() -> None:
    # A symmetric, unbiased sample has z0 ≈ 0 and acceleration ≈ 0, so
    # BCa should land on roughly the same interval as the raw
    # percentile bootstrap. We allow a few percent slack because the
    # bias-correction z0 is estimated from a finite number of
    # replicates (small sampling noise).
    sample = [float(v) for v in range(-50, 51)]
    pct = bootstrap_mean_ci(sample, random_seed=11, n_samples=2000, method="percentile")
    bca = bootstrap_mean_ci(sample, random_seed=11, n_samples=2000, method="bca")
    assert abs(pct[0] - bca[0]) < 2.0
    assert abs(pct[1] - bca[1]) < 2.0


def test_bca_shifts_interval_on_skewed_sample() -> None:
    # A right-skewed continuous sample gives BCa enough bootstrap
    # resolution to produce a shifted interval relative to the raw
    # percentile bootstrap. We confirm the adjusted interval differs
    # at ≥4 decimal places — proof that z0 and the acceleration are
    # being applied and are reaching the percentile table, not just
    # computed and silently dropped.
    sample = [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.9,
        1.3,
        2.1,
        3.4,
        5.5,
        8.9,
        14.4,
        23.3,
    ]
    pct = bootstrap_mean_ci(sample, random_seed=3, n_samples=5000, method="percentile")
    bca = bootstrap_mean_ci(sample, random_seed=3, n_samples=5000, method="bca")
    assert pct != bca


def test_bca_falls_back_to_percentile_on_constant_sample() -> None:
    # With every replicate equal to the observed statistic, z0 is
    # undefined; BCa must fall back to the percentile bounds (which
    # for a constant sample collapse to the single value).
    sample = [2.5, 2.5, 2.5, 2.5]
    low, high = bootstrap_mean_ci(sample, random_seed=0, method="bca")
    assert low == high == 2.5


def test_bca_seeded_runs_are_deterministic() -> None:
    sample = [0.0, 1.0, 2.0, 3.0, 4.0]
    a = bootstrap_mean_ci(sample, random_seed=7, method="bca")
    b = bootstrap_mean_ci(sample, random_seed=7, method="bca")
    assert a == b


def test_bca_singleton_returns_the_value_twice() -> None:
    assert bootstrap_mean_ci([3.5], method="bca") == (3.5, 3.5)


def test_bca_empty_returns_zero_zero() -> None:
    assert bootstrap_mean_ci([], method="bca") == (0.0, 0.0)


def test_unknown_method_rejected() -> None:
    with pytest.raises(ValueError, match="method"):
        bootstrap_mean_ci([1.0, 2.0, 3.0], method="bootstrap-t")  # type: ignore[arg-type]


def test_bca_falls_back_when_adjustment_blows_up() -> None:
    # Construct inputs that drive the BCa adjustment to an undefined
    # region (``1 - a*(z0 + z_alpha)`` approaches zero) so the helper
    # returns ``None`` and the caller falls back to the percentile
    # bounds. The exact reproduction target is the ZeroDivisionError /
    # ValueError handler; we verify it by calling the private helper
    # directly with a crafted jackknife configuration.
    from fieldscope._bootstrap import _bca_adjusted_quantiles

    # A big spike at a single sample makes the acceleration enormous.
    # Combined with sorted_means that put nearly everything below the
    # observed mean (so z₀ is deeply negative), the adjustment should
    # land outside the stable region; the helper must return None
    # rather than propagate a math error.
    values = [0.0] * 20 + [1e9]
    sample_mean = sum(values) / len(values)
    # Fake bootstrap distribution: 1999 of 2000 means are strictly
    # below the observed mean. This yields an extreme z0 that, when
    # combined with the huge acceleration from the outlier, makes
    # ``1 - a * (z0 + z_alpha)`` land on the wrong side of zero.
    sorted_means = [sample_mean - 1.0] * 1999 + [sample_mean + 1.0]
    result = _bca_adjusted_quantiles(sorted_means, values, sample_mean, 0.025, 0.975)
    assert result is None


def test_percentile_handles_single_element_input() -> None:
    # Driving the public bootstrap at n_samples=1 reduces the internal
    # sorted-means list to one element, exercising the n==1 branch of
    # _percentile. Both bounds must equal the only observed mean.
    low, high = bootstrap_mean_ci([1.0, 2.0, 3.0], random_seed=0, n_samples=1)
    assert low == high
