"""Per-session report composing scored metrics.

:class:`SessionReport` holds the output of running one or more
:class:`Metric` instances against a single :class:`Session`. It
round-trips to disk as JSON (same atomic-write pattern as
:class:`Session`) and renders a compact markdown summary suitable for
the ``fieldscope report`` CLI.

Multi-session aggregation (bootstrap CIs across many sessions) will
live in a sibling :class:`AggregateReport` class in a later release;
keeping the per-session shape small and sharp now makes that split
cleaner later.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from fieldscope._io import atomic_write_text
from fieldscope.exceptions import SchemaError, SessionError, SessionVersionError
from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.session import Session


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionReport:
    """Scored metrics for a single :class:`Session`.

    Parameters
    ----------
    session_id : str
        The session the report describes. Matches
        :attr:`Session.session_id`.
    results : tuple[MetricResult, ...]
        One result per metric scored. Order is preserved as given to
        :meth:`compute`.
    schema_version : int, optional
        On-disk schema version; defaults to
        :attr:`SessionReport.SCHEMA_VERSION`. Reports loaded from
        newer schema versions raise :class:`SessionVersionError`.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    session_id: str
    results: tuple[MetricResult, ...]
    schema_version: int = field(default=SCHEMA_VERSION)

    def __post_init__(self) -> None:
        """Reject report payloads written by a newer :mod:`fieldscope`."""
        if self.schema_version > type(self).SCHEMA_VERSION:
            raise SessionVersionError(
                f"Report was written with schema_version={self.schema_version}, "
                f"but this fieldscope release only supports up to "
                f"schema_version={type(self).SCHEMA_VERSION}."
            )

    def __iter__(self) -> Iterator[MetricResult]:
        """Iterate over :class:`MetricResult` entries in insertion order."""
        return iter(self.results)

    def __len__(self) -> int:
        """Return the number of metrics in the report."""
        return len(self.results)

    def get(self, metric_id: str) -> MetricResult:
        """Return the first result matching ``metric_id``.

        Parameters
        ----------
        metric_id : str
            The identifier to look up.

        Returns
        -------
        MetricResult
            The matching result.

        Raises
        ------
        KeyError
            If no result has the requested ``metric_id``.
        """
        for result in self.results:
            if result.metric_id == metric_id:
                return result
        raise KeyError(f"No metric with id {metric_id!r} in this report.")

    @classmethod
    def compute(cls, session: Session, metrics: Sequence[Metric]) -> SessionReport:
        """Score ``session`` with every metric in ``metrics``.

        Parameters
        ----------
        session : Session
            The session to score.
        metrics : Sequence[Metric]
            Metric instances to run, in order. Each is called once via
            :meth:`Metric.score`.

        Returns
        -------
        SessionReport
            Report carrying one :class:`MetricResult` per metric.
        """
        results = tuple(metric.score(session) for metric in metrics)
        return cls(session_id=session.session_id, results=results)

    def to_dict(self) -> dict[str, object]:
        """Serialize this report to a JSON-ready dict."""
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "results": [result.to_dict() for result in self.results],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> SessionReport:
        """Reconstruct a report from its dict representation."""
        schema_version = _require_int(data, "schema_version")
        session_id = _require_str(data, "session_id")
        raw_results = _require_list(data, "results")
        unknown = set(data) - {"schema_version", "session_id", "results"}
        if unknown:
            raise SchemaError(
                f"Unknown top-level fields in report payload: {sorted(unknown)}. "
                f"Expected keys: ['schema_version', 'session_id', 'results']."
            )
        results = tuple(_parse_result(index, item) for index, item in enumerate(raw_results))
        return cls(
            schema_version=schema_version,
            session_id=session_id,
            results=results,
        )

    def save(self, path: str | Path) -> None:
        """Write this report to ``path`` as JSON, atomically.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file. The parent directory must already exist.

        Raises
        ------
        SessionError
            If the destination cannot be written.
        """
        target = Path(path)
        try:
            payload = json.dumps(self.to_dict(), indent=2, sort_keys=False)
            atomic_write_text(target, payload + "\n")
        except OSError as exc:
            raise SessionError(
                f"Failed to write report to {target}: {exc}. "
                f"Check that the parent directory exists and is writable."
            ) from exc

    @classmethod
    def from_log(cls, path: str | Path) -> SessionReport:
        """Load a report from a JSON file previously written by :meth:`save`."""
        target = Path(path)
        try:
            text = target.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"Failed to read report from {target}: {exc}.") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(
                f"File {target} is not valid JSON: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})."
            ) from exc
        if not isinstance(data, dict):
            raise SchemaError(
                f"Report file {target} must contain a JSON object at the top "
                f"level; got {type(data).__name__}."
            )
        return cls.from_dict(data)

    def to_markdown(self) -> str:
        """Render a compact markdown summary of this report.

        The summary is designed for console output and Git-friendly
        diffs — one overview table at the top, followed by one
        detail section per metric. Nested list/dict details with
        more than ten entries are rendered as a count so sessions
        with thousands of tool calls stay readable.

        Returns
        -------
        str
            Markdown text ending with a trailing newline.
        """
        lines: list[str] = []
        lines.append(f"# Session report — {self.session_id}")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|------:|")
        for result in self.results:
            lines.append(f"| {result.metric_id} | {result.value:.4g} |")
        lines.append("")
        for result in self.results:
            lines.append(f"## {result.metric_id}")
            lines.append("")
            lines.append(f"- value: {result.value:.4g}")
            for key, value in result.details.items():
                lines.append(f"- {key}: {_render_detail(value)}")
            lines.append("")
        return "\n".join(lines) + "\n"


def _render_detail(value: object) -> str:
    if isinstance(value, (bool, int, float, str)):
        return str(value)
    if isinstance(value, list):
        if len(value) > 10:
            return f"<{len(value)} items>"
        return json.dumps(value)
    if isinstance(value, dict):
        if len(value) > 10:
            return f"<dict with {len(value)} keys>"
        return json.dumps(value)
    return repr(value)


def _parse_result(index: int, item: object) -> MetricResult:
    if not isinstance(item, Mapping):
        raise SchemaError(f"results[{index}] must be a JSON object, got {type(item).__name__}.")
    try:
        return MetricResult.from_dict(item)
    except SchemaError as exc:
        raise SchemaError(f"results[{index}]: {exc}") from exc


def _require_int(data: Mapping[str, object], key: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise SchemaError(f"Field {key!r} must be an int, got {type(value).__name__}.")
    return value


def _require_str(data: Mapping[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise SchemaError(f"Field {key!r} must be a str, got {type(value).__name__}.")
    return value


def _require_list(data: Mapping[str, object], key: str) -> Sequence[object]:
    value = data.get(key)
    if not isinstance(value, list):
        raise SchemaError(f"Field {key!r} must be a list, got {type(value).__name__}.")
    return value


__all__ = ["SessionReport"]
