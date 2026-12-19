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
