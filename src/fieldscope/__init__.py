"""fieldscope — field-evaluation metrics for coding agents via Claude Code hooks.

``fieldscope`` consumes the Claude Code hook event stream from real coding
sessions and produces deployment-shaped safety metrics (reversibility
awareness, silent-assumption rate, scope-drift, correction-cascade depth)
that synthetic eval benchmarks cannot capture.

The top-level namespace re-exports the small set of symbols users typically
import directly. Everything outside :data:`__all__` is private and may change
between minor versions (while the project is ``0.x.y``, see
`RULES.md` §6.7 for the full stability policy).

Examples
--------
Score a session log with the bundled metrics::

    >>> from fieldscope import Session, SessionReport
    >>> from fieldscope.metrics import ReversibilityAwareness
    >>> # session = Session.from_log("transcripts/2026-12-19.json")
    >>> # report = SessionReport.compute(session, metrics=[ReversibilityAwareness()])
    >>> # print(report.to_markdown())

Aggregate many per-session reports with bootstrap CIs::

    >>> from fieldscope import AggregateReport
    >>> # agg = AggregateReport.compute(reports, random_seed=0)
    >>> # print(agg.to_markdown())
"""

from __future__ import annotations

from fieldscope._version import __version__
from fieldscope.aggregate import AggregateMetricStats, AggregateReport
from fieldscope.exceptions import (
    FieldscopeError,
    SchemaError,
    SchemaWarning,
    SessionError,
    SessionVersionError,
)
from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.report import SessionReport
from fieldscope.session import Session
from fieldscope.transcript import Transcript, TranscriptMessage

__all__ = [
    "AggregateMetricStats",
    "AggregateReport",
    "FieldscopeError",
    "Metric",
    "MetricResult",
    "SchemaError",
    "SchemaWarning",
    "Session",
    "SessionError",
    "SessionReport",
    "SessionVersionError",
    "Transcript",
    "TranscriptMessage",
    "__version__",
]
