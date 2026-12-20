"""Base contract for every :mod:`fieldscope` metric.

A metric is a stateful configuration object with one required method:
:meth:`Metric.score`, which consumes a :class:`Session` and returns a
:class:`MetricResult`. Users plug in custom metrics by subclassing
:class:`Metric` and overriding :meth:`score`; everything else — the
``metric_id`` class attribute, the display ``name`` property, the
:class:`MetricResult` contract — comes for free.

Design notes
------------
- Exactly one abstract method — ``score`` — so a subclass only has
  to implement scoring logic. Keep the extension surface small.
- ``metric_id`` is a :class:`ClassVar` so serialized
  :class:`MetricResult` payloads can round-trip without the metric
  instance (and without tying the ID to construction-time state).
- :class:`MetricResult` is :func:`frozen <dataclasses.dataclass>` but
  the ``details`` dict is stored by reference — users should treat it
  as read-only. (A :class:`types.MappingProxyType` wrapper would
  guarantee this at the cost of blocking third-party JSON encoders,
  and the tradeoff is not worth it.)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from fieldscope.exceptions import SchemaError
from fieldscope.session import Session


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricResult:
    """Scored output of one :class:`Metric` on one :class:`Session`.

    Parameters
    ----------
    metric_id : str
        Stable identifier for the metric that produced this result.
        Matches :attr:`Metric.metric_id` on the producing class.
    value : float
        Primary scalar score. Interpretation is metric-specific; each
        metric documents its own range and direction (higher-is-better
        vs. higher-is-worse).
    details : dict[str, object], optional
        Metric-specific breakdown (per-tool-call levels, per-event
        flags, etc.). Shape is documented by each metric.

    Notes
    -----
    Round-trip through :meth:`to_dict` and :meth:`from_dict` is
    lossless *provided* every value in ``details`` is JSON-serializable.

    **Degraded results carry a sentinel ``value`` and a non-``"ok"``
    ``details["status"]``.** The convention across bundled metrics
    is ``value=0.0`` on degradation (e.g. ``status="no_transcript"``,
    ``"no_intent"``, ``"single_turn"``, ``"no_high_severity_calls"``).
    If you aggregate ``value`` across many sessions **without first
    filtering by status**, degraded sessions will bias the mean
    toward zero. :meth:`fieldscope.AggregateReport.compute` filters
    them by default via :func:`default_include_predicate`; if you
    call :func:`fieldscope._bootstrap.bootstrap_mean_ci` or compute a
    mean by hand, you must filter yourself.
    """

    metric_id: str
    value: float
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize this result to a JSON-ready dict.

        Returns
        -------
        dict[str, object]
            Mapping with ``metric_id``, ``value``, and a copy of
            ``details`` (so callers may mutate the returned dict
            without affecting the source :class:`MetricResult`).
        """
        return {
            "metric_id": self.metric_id,
            "value": self.value,
            "details": dict(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MetricResult:
        """Reconstruct a result from its dict representation.

        Parameters
        ----------
        data : Mapping[str, object]
            Mapping with ``metric_id`` (str), ``value`` (float or int),
            and ``details`` (dict).

        Returns
        -------
        MetricResult
            Reconstructed result.

        Raises
        ------
        SchemaError
            If any required field is missing or has the wrong type.
        """
        metric_id = data.get("metric_id")
        if not isinstance(metric_id, str):
            raise SchemaError(
                f"MetricResult field 'metric_id' must be a str, got {type(metric_id).__name__}."
            )
        raw_value = data.get("value")
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise SchemaError(
                f"MetricResult field 'value' must be a number, got {type(raw_value).__name__}."
            )
        details = data.get("details", {})
        if not isinstance(details, dict):
            raise SchemaError(
                f"MetricResult field 'details' must be a dict, got {type(details).__name__}."
            )
        return cls(metric_id=metric_id, value=float(raw_value), details=dict(details))


class Metric(ABC):
    """Base class every :mod:`fieldscope` metric inherits from.

    Subclasses override exactly one method, :meth:`score`, and set one
    class attribute, :attr:`metric_id`. Everything else is optional.

    Attributes
    ----------
    metric_id : ClassVar[str]
        Stable, machine-readable identifier (snake_case). Overridden
        per subclass; the empty string on the base is a deliberate
        "not a real metric" sentinel.
    value_range : ClassVar[tuple[float, float] | None]
        Declared lower/upper bound on :attr:`MetricResult.value`, or
        ``None`` for unbounded metrics. :class:`fieldscope.AggregateReport`
        uses this to clamp bootstrap confidence intervals that would
        otherwise leak past the known range. The default ``None``
        means "no clamping" and is appropriate for metrics whose range
        is unknown or data-dependent (counts, latencies, etc.).

    Examples
    --------
    >>> from fieldscope.metrics import Metric, MetricResult
    >>> from fieldscope import Session
    >>> class ToolCallCount(Metric):
    ...     metric_id = "tool_call_count"
    ...
    ...     def score(self, session: Session) -> MetricResult:
    ...         from fieldscope.events import PreToolUseEvent
    ...
    ...         n = sum(1 for e in session if isinstance(e, PreToolUseEvent))
    ...         return MetricResult(metric_id=self.metric_id, value=float(n))
    """

    metric_id: ClassVar[str] = ""
    value_range: ClassVar[tuple[float, float] | None] = None

    @abstractmethod
    def score(self, session: Session) -> MetricResult:
        """Compute this metric on one session.

        Parameters
        ----------
        session : Session
            The session to score. Implementations should treat it as
            read-only.

        Returns
        -------
        MetricResult
            Result whose :attr:`MetricResult.metric_id` equals this
            metric's :attr:`metric_id`.
        """

    @property
    def name(self) -> str:
        """Human-readable display name; defaults to the class name."""
        return type(self).__name__


__all__ = ["Metric", "MetricResult"]
