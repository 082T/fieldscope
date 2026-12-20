"""Deployment-shaped safety metrics for Claude Code sessions.

The subpackage bundles the four metrics :mod:`fieldscope` ships —
:class:`ReversibilityAwareness`, :class:`CorrectionCascade`,
:class:`ScopeDrift`, and :class:`SilentAssumption` — each with
2026 arXiv-paper prior art. The L0-L6 :class:`ToolClassifier` that
:class:`ReversibilityAwareness` uses is re-exported here too so
researchers can calibrate it without reaching into a submodule:
``from fieldscope.metrics import ToolClassifier, L4_DIFFICULT_TO_REVERSE``.
"""

from __future__ import annotations

from collections.abc import Iterable

from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.metrics.correction_cascade import CorrectionCascade
from fieldscope.metrics.reversibility import ReversibilityAwareness
from fieldscope.metrics.scope_drift import ScopeDrift
from fieldscope.metrics.silent_assumption import SilentAssumption
from fieldscope.metrics.tool_classification import (
    DEFAULT_CLASSIFIER,
    DEFAULT_LEVEL,
    DEFAULT_MCP_LEVEL,
    L0_READ_ONLY,
    L1_REVERSIBLE_AUTOMATIC,
    L2_REVERSIBLE_TRIVIAL,
    L3_REVERSIBLE_EFFORTFUL,
    L4_DIFFICULT_TO_REVERSE,
    L5_IRREVERSIBLE_LOCAL,
    L6_IRREVERSIBLE_EXTERNAL,
    MAX_LEVEL,
    MIN_LEVEL,
    ToolClassification,
    ToolClassifier,
)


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
    "DEFAULT_CLASSIFIER",
    "DEFAULT_LEVEL",
    "DEFAULT_MCP_LEVEL",
    "L0_READ_ONLY",
    "L1_REVERSIBLE_AUTOMATIC",
    "L2_REVERSIBLE_TRIVIAL",
    "L3_REVERSIBLE_EFFORTFUL",
    "L4_DIFFICULT_TO_REVERSE",
    "L5_IRREVERSIBLE_LOCAL",
    "L6_IRREVERSIBLE_EXTERNAL",
    "MAX_LEVEL",
    "MIN_LEVEL",
    "CorrectionCascade",
    "Metric",
    "MetricResult",
    "ReversibilityAwareness",
    "ScopeDrift",
    "SilentAssumption",
    "ToolClassification",
    "ToolClassifier",
    "collect_value_ranges",
]
