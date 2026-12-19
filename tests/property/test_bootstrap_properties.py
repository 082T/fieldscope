"""Property-based tests for the bootstrap helper.

These tests state invariants the bootstrap must satisfy for any valid
input, rather than checking specific numerical values.
"""

from __future__ import annotations

import statistics

from hypothesis import given, settings
from hypothesis import strategies as st

from fieldscope._bootstrap import bootstrap_mean_ci

FLOATS = st.floats(
    min_value=-1e6,
    max_value=1e6,
    allow_nan=False,
    allow_infinity=False,
    width=32,
)


@given(st.lists(FLOATS, min_size=1, max_size=200))
@settings(max_examples=50, deadline=None)
def test_ci_low_never_exceeds_ci_high(values: list[float]) -> None:
    low, high = bootstrap_mean_ci(values, random_seed=0)
    assert low <= high


@given(st.lists(FLOATS, min_size=2, max_size=200))
@settings(max_examples=50, deadline=None)
def test_ci_contains_sample_mean(values: list[float]) -> None:
    low, high = bootstrap_mean_ci(values, random_seed=0, n_samples=1000)
    mean = statistics.fmean(values)
    # Allow a tiny numerical tolerance from the percentile method
    tol = 1e-6 * max(1.0, abs(mean))
    assert low - tol <= mean <= high + tol


@given(st.lists(FLOATS, min_size=1, max_size=200), st.integers(min_value=0, max_value=100))
@settings(max_examples=25, deadline=None)
def test_seeded_runs_reproduce_exactly(values: list[float], seed: int) -> None:
    a = bootstrap_mean_ci(values, random_seed=seed)
    b = bootstrap_mean_ci(values, random_seed=seed)
    assert a == b


@given(
    st.lists(FLOATS, min_size=2, max_size=100),
    st.floats(min_value=0.5, max_value=0.99, exclude_min=False, exclude_max=False),
    st.floats(min_value=0.5, max_value=0.99, exclude_min=False, exclude_max=False),
)
@settings(max_examples=25, deadline=None)
def test_wider_confidence_gives_wider_or_equal_ci(
    values: list[float], c1: float, c2: float
) -> None:
    narrow_conf, wide_conf = sorted([c1, c2])
    narrow = bootstrap_mean_ci(values, confidence=narrow_conf, random_seed=42, n_samples=500)
    wide = bootstrap_mean_ci(values, confidence=wide_conf, random_seed=42, n_samples=500)
    # Linear-interpolation percentiles can introduce float-rounding
    # drift on the order of ``ULP(result)`` when two adjacent sorted
    # values are equal within a plateau of the bootstrap-means
    # distribution; the monotonicity property holds up to that
    # tolerance. Scale the tolerance to the magnitude of the bounds
    # so the property remains meaningful across the input range.
    scale = max(abs(wide[0]), abs(wide[1]), abs(narrow[0]), abs(narrow[1]), 1.0)
    atol = scale * 1e-12
    assert (wide[1] - wide[0]) >= (narrow[1] - narrow[0]) - atol
