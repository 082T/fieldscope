"""Deployment-shaped safety metrics for Claude Code sessions.

The subpackage bundles the four metrics :mod:`fieldscope` ships —
:class:`ReversibilityAwareness`, :class:`CorrectionCascade`,
:class:`ScopeDrift`, and :class:`SilentAssumption` — each with
2026 arXiv-paper prior art.

Only the :class:`Metric` base contract and the per-metric scorer
classes are re-exported here; implementation helpers (tool
classification rules, heuristic regexes) stay private to each
metric's module.
"""

from __future__ import annotations

from collections.abc import Iterable

from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.metrics.correction_cascade import CorrectionCascade
from fieldscope.metrics.reversibility import ReversibilityAwareness
from fieldscope.metrics.scope_drift import ScopeDrift
from fieldscope.metrics.silent_assumption import SilentAssumption


def collect_value_ranges(
    metrics: Iterable[Metric | type[Metric]],
) -> dict[str, tuple[float, float]]:
    """Extract ``{metric_id: value_range}`` from the given metrics.

    Skips metrics whose :attr:`Metric.value_range` is ``None``. The
    returned mapping is the shape :meth:`AggregateReport.compute`
    expects via its ``value_ranges`` kwarg, so bounded metrics can
    have their bootstrap CIs clamped automatically.
    """
    ranges: dict[str, tuple[float, float]] = {}
    for metric in metrics:
        if metric.value_range is not None:
            ranges[metric.metric_id] = metric.value_range
    return ranges


__all__ = [
    "CorrectionCascade",
    "Metric",
    "MetricResult",
    "ReversibilityAwareness",
    "ScopeDrift",
    "SilentAssumption",
    "collect_value_ranges",
]
