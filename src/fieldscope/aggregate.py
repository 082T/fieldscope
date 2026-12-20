"""Multi-session aggregation with bootstrap confidence intervals.

An :class:`AggregateReport` composes any sequence of
:class:`SessionReport`s into per-metric summary statistics plus
percentile-bootstrap confidence intervals over the sample mean. This
is the shape a field-vs-synthetic comparison needs: compute fieldscope
on real sessions, compute fieldscope on a synthetic benchmark,
compare the two aggregates.

Heterogeneous reports are supported — a metric need not appear in
every input report. The aggregate carries ``n`` per metric so the
denominators are explicit.

Design notes
------------
- Bootstrap is pure-Python (see :mod:`fieldscope._bootstrap`); no
  numpy / scipy dependency.
- :class:`AggregateMetricStats` carries the raw per-session ``values``
  so downstream code can re-bootstrap with different parameters
  without recomputing per-session scores.
- Round-trips through :meth:`to_dict` / :meth:`from_dict` and
  :meth:`save` / :meth:`from_log` the same way :class:`SessionReport`
  does, with a ``schema_version`` guard.
"""

from __future__ import annotations

import hashlib
import json
import platform as _platform
import statistics
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from fieldscope._bootstrap import BootstrapMethod, bootstrap_mean_ci
from fieldscope._io import atomic_write_text
from fieldscope._version import __version__
from fieldscope.exceptions import SchemaError, SessionError, SessionVersionError
from fieldscope.metrics.base import MetricResult
from fieldscope.report import SessionReport

IncludePredicate = Callable[[MetricResult], bool]


def default_include_predicate(result: MetricResult) -> bool:
    """Include ``result`` iff its ``details["status"]`` is missing or ``"ok"``.

    Metrics signal unmeasurable sessions by setting a non-``"ok"``
    ``status`` in their details payload (e.g. ``"no_transcript"``,
    ``"no_intent"``). Filtering these before aggregating prevents a
    corpus of mostly-unmeasurable sessions from biasing the mean
    toward whatever the degenerate value happens to be.

    Callers who want to aggregate everything can pass
    ``include_predicate=lambda _: True``.
    """
    status = result.details.get("status")
    if status is None:
        return True
    return status == "ok"


@dataclass(frozen=True, slots=True, kw_only=True)
class AggregateMetricStats:
    """Per-metric aggregate summary across many sessions.

    Parameters
    ----------
    metric_id : str
        Identifier matching :attr:`Metric.metric_id`.
    n : int
        Number of sessions that contributed an **included** value for
        this metric (after the aggregate's include predicate ran).
        May be less than the outer ``n_sessions`` when the metric
        wasn't run on every session or when the include predicate
        filtered some sessions out.
    n_excluded : int
        Number of sessions that produced a result for this metric
        but were filtered out by the include predicate (e.g. because
        they carried a non-``"ok"`` status).
    excluded_statuses : dict[str, int]
        Count of excluded sessions by the ``status`` string they
        carried. Lets callers see *why* sessions were dropped without
        re-running the pipeline.
    mean : float
        Sample mean of the included ``values``.
    median : float
        Sample median of the included ``values``.
    stdev : float
        Sample standard deviation (Bessel-corrected); ``0.0`` when
        ``n < 2``.
    ci_low : float
    ci_high : float
        Two-sided percentile bootstrap CI for the mean at
        :attr:`confidence`.
    confidence : float
        Confidence level the CI was computed at (e.g. ``0.95``).
    values : tuple[float, ...]
        The included per-session values that went into the aggregate,
        preserved so downstream code can re-bootstrap without
        recomputing per-session scores.

    Notes
    -----
    :attr:`excluded_statuses` is a plain :class:`dict` on an otherwise
    frozen dataclass. Callers must treat it as read-only — mutating
    the returned mapping will silently diverge the in-memory object
    from its ``to_dict`` / ``from_dict`` round-trip.
    """

    metric_id: str
    n: int
    mean: float
    median: float
    stdev: float
    ci_low: float
    ci_high: float
    confidence: float
    values: tuple[float, ...]
    n_excluded: int = 0
    excluded_statuses: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-ready dict."""
        return {
            "metric_id": self.metric_id,
            "n": self.n,
            "mean": self.mean,
            "median": self.median,
            "stdev": self.stdev,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "confidence": self.confidence,
            "values": list(self.values),
            "n_excluded": self.n_excluded,
            "excluded_statuses": dict(self.excluded_statuses),
        }

    _KNOWN_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "metric_id",
            "n",
            "mean",
            "median",
            "stdev",
            "ci_low",
            "ci_high",
            "confidence",
            "values",
            "n_excluded",
            "excluded_statuses",
        }
    )

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> AggregateMetricStats:
        """Reconstruct from its dict representation."""
        unknown = set(data) - cls._KNOWN_KEYS
        if unknown:
            raise SchemaError(f"Unknown fields in AggregateMetricStats payload: {sorted(unknown)}.")
        metric_id = _require_str(data, "metric_id")
        n = _require_int(data, "n")
        mean = _require_number(data, "mean")
        median = _require_number(data, "median")
        stdev = _require_number(data, "stdev")
        ci_low = _require_number(data, "ci_low")
        ci_high = _require_number(data, "ci_high")
        confidence = _require_number(data, "confidence")
        values = _require_list(data, "values")
        raw_values: list[float] = []
        for index, item in enumerate(values):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise SchemaError(f"values[{index}] must be a number, got {type(item).__name__}.")
            raw_values.append(float(item))
        n_excluded_raw = data.get("n_excluded", 0)
        if isinstance(n_excluded_raw, bool) or not isinstance(n_excluded_raw, int):
            raise SchemaError(
                f"Field 'n_excluded' must be an int, got {type(n_excluded_raw).__name__}."
            )
        excluded_statuses_raw = data.get("excluded_statuses", {})
        if not isinstance(excluded_statuses_raw, dict):
            raise SchemaError(
                f"Field 'excluded_statuses' must be a dict, "
                f"got {type(excluded_statuses_raw).__name__}."
            )
        excluded_statuses: dict[str, int] = {}
        for key, value in excluded_statuses_raw.items():
            if not isinstance(key, str):
                raise SchemaError(f"excluded_statuses keys must be str, got {type(key).__name__}.")
            if isinstance(value, bool) or not isinstance(value, int):
                raise SchemaError(
                    f"excluded_statuses[{key!r}] must be int, got {type(value).__name__}."
                )
            excluded_statuses[key] = value
        return cls(
            metric_id=metric_id,
            n=n,
            mean=mean,
            median=median,
            stdev=stdev,
            ci_low=ci_low,
            ci_high=ci_high,
            confidence=confidence,
            values=tuple(raw_values),
            n_excluded=n_excluded_raw,
            excluded_statuses=excluded_statuses,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AggregateReport:
    """Aggregate metric stats over many :class:`SessionReport`s.

    Parameters
    ----------
    n_sessions : int
        Total number of session reports that went into the aggregate.
        Note: a given metric's :attr:`AggregateMetricStats.n` may be
        less than this when the metric wasn't run on every session.
    confidence : float
        Confidence level used for every per-metric CI.
    n_bootstrap : int
        Number of bootstrap resamples per metric.
    stats : dict[str, AggregateMetricStats]
        Per-metric aggregate summaries, keyed by ``metric_id``.
    random_seed : int, optional
        Seed used for the bootstrap RNG, for reproducibility. Defaults
        to ``None`` (system entropy).
    manifest : dict[str, object], optional
        Reproducibility fingerprint captured at compute time —
        :mod:`fieldscope` version, Python version, platform tag, a
        SHA-256 of the classifier rule tables, and the sorted list of
        input session IDs. Lets a paper reader verify that a cited
        number was produced by the exact code they're looking at.
        Defaults to an empty dict for hand-constructed reports.
    schema_version : int, optional
        On-disk schema version; defaults to
        :attr:`AggregateReport.SCHEMA_VERSION`. Reports loaded from
        newer schema versions raise :class:`SessionVersionError`.

    Notes
    -----
    :attr:`stats` and :attr:`manifest` are plain mutable dicts on
    an otherwise frozen dataclass. Mutating them
    (``report.stats.pop(...)``) will silently diverge the in-memory
    object from its on-disk round-trip; treat the mappings as
    read-only or deep-copy before editing.
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    n_sessions: int
    confidence: float
    n_bootstrap: int
    stats: dict[str, AggregateMetricStats]
    random_seed: int | None = None
    manifest: dict[str, object] = field(default_factory=dict)
    schema_version: int = field(default=SCHEMA_VERSION)

    def __post_init__(self) -> None:
        """Reject payloads written by a newer :mod:`fieldscope`."""
        if self.schema_version > type(self).SCHEMA_VERSION:
            raise SessionVersionError(
                f"Aggregate report was written with "
                f"schema_version={self.schema_version}, but this release only "
                f"supports up to schema_version={type(self).SCHEMA_VERSION}."
            )

    def __len__(self) -> int:
        """Return the number of metrics summarized."""
        return len(self.stats)

    def __iter__(self) -> Iterator[AggregateMetricStats]:
        """Iterate over the per-metric stats in insertion order."""
        return iter(self.stats.values())

    def get(self, metric_id: str) -> AggregateMetricStats:
        """Return the aggregate stats for ``metric_id``.

        Raises
        ------
        KeyError
            If no metric with that id is in the aggregate.
        """
        try:
            return self.stats[metric_id]
        except KeyError as exc:
            raise KeyError(f"No metric with id {metric_id!r} in this aggregate.") from exc

    @classmethod
    def compute(
        cls,
        reports: Sequence[SessionReport],
        *,
        confidence: float = 0.95,
        n_bootstrap: int = 1000,
        random_seed: int | None = None,
        include_predicate: IncludePredicate | None = None,
        value_ranges: Mapping[str, tuple[float, float]] | None = None,
        bootstrap_method: BootstrapMethod = "percentile",
    ) -> AggregateReport:
        """Aggregate a sequence of per-session reports.

        Parameters
        ----------
        reports : Sequence[SessionReport]
            Per-session reports to summarize. The ordering of metric
            ids in the output follows first appearance across
            ``reports``.
        confidence : float, optional
            Two-sided confidence level for each metric's bootstrap CI.
            Defaults to ``0.95``.
        n_bootstrap : int, optional
            Number of bootstrap resamples per metric.
        random_seed : int, optional
            Seed for the bootstrap RNG.
        include_predicate : Callable[[MetricResult], bool], optional
            Which per-session results to include. Defaults to
            :func:`default_include_predicate`, which drops results
            carrying a non-``"ok"`` ``status`` so unmeasurable
            sessions don't dilute the mean. Pass
            ``lambda _: True`` to aggregate everything.
        value_ranges : Mapping[str, tuple[float, float]], optional
            Per-metric ``(lo, hi)`` bounds used to clamp the percentile
            bootstrap CI. Bounded metrics (fractions, ratios in
            ``[0, 1]``) can produce CIs that leak past the known range
            at small ``n`` with boundary-piled samples; clamping keeps
            the interval honest. Build the mapping with
            :func:`collect_value_ranges` or pass a hand-built dict.
        bootstrap_method : {"percentile", "bca"}, optional
            Bootstrap CI method. Defaults to ``"percentile"`` (raw
            bootstrap quantiles). Pass ``"bca"`` for Efron's
            bias-corrected and accelerated bootstrap — recommended
            when the per-session value distribution is skewed or
            piles against a bound; the adjustment is automatically
            captured in :attr:`manifest` so a paper reader can tell
            which method produced the reported numbers.

        Returns
        -------
        AggregateReport
            New aggregate report.
        """
        predicate = include_predicate or default_include_predicate
        ranges: Mapping[str, tuple[float, float]] = value_ranges or {}
        values_by_metric: dict[str, list[float]] = {}
        excluded_by_metric: dict[str, dict[str, int]] = {}
        for report in reports:
            for result in report:
                if predicate(result):
                    values_by_metric.setdefault(result.metric_id, []).append(result.value)
                else:
                    status = result.details.get("status")
                    status_key = status if isinstance(status, str) else "unknown"
                    bucket = excluded_by_metric.setdefault(result.metric_id, {})
                    bucket[status_key] = bucket.get(status_key, 0) + 1
                    # ensure metric appears in output even if all sessions excluded
                    values_by_metric.setdefault(result.metric_id, [])

        stats: dict[str, AggregateMetricStats] = {}
        for metric_id, values in values_by_metric.items():
            ci_low, ci_high = bootstrap_mean_ci(
                values,
                confidence=confidence,
                n_samples=n_bootstrap,
                random_seed=random_seed,
                method=bootstrap_method,
            )
            if metric_id in ranges:
                lo, hi = ranges[metric_id]
                ci_low = max(lo, min(hi, ci_low))
                ci_high = max(lo, min(hi, ci_high))
                # Independently clamping each bound to [lo, hi] can
                # invert the interval if both landed outside the range
                # on opposite sides (unreachable with the current
                # include_predicate but trivial to defend against).
                if ci_low > ci_high:
                    ci_low, ci_high = ci_high, ci_low
            excluded = excluded_by_metric.get(metric_id, {})
            stats[metric_id] = AggregateMetricStats(
                metric_id=metric_id,
                n=len(values),
                mean=statistics.fmean(values) if values else 0.0,
                median=statistics.median(values) if values else 0.0,
                stdev=statistics.stdev(values) if len(values) >= 2 else 0.0,
                ci_low=ci_low,
                ci_high=ci_high,
                confidence=confidence,
                values=tuple(values),
                n_excluded=sum(excluded.values()),
                excluded_statuses=dict(excluded),
            )
        return cls(
            n_sessions=len(reports),
            confidence=confidence,
            n_bootstrap=n_bootstrap,
            random_seed=random_seed,
            stats=stats,
            manifest=_build_manifest(reports, bootstrap_method=bootstrap_method),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-ready dict."""
        return {
            "schema_version": self.schema_version,
            "n_sessions": self.n_sessions,
            "confidence": self.confidence,
            "n_bootstrap": self.n_bootstrap,
            "stats": {k: v.to_dict() for k, v in self.stats.items()},
            "random_seed": self.random_seed,
            "manifest": dict(self.manifest),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> AggregateReport:
        """Reconstruct from its dict representation."""
        schema_version = _require_int(data, "schema_version")
        n_sessions = _require_int(data, "n_sessions")
        confidence = _require_number(data, "confidence")
        n_bootstrap = _require_int(data, "n_bootstrap")
        raw_seed = data.get("random_seed")
        if raw_seed is not None and (isinstance(raw_seed, bool) or not isinstance(raw_seed, int)):
            raise SchemaError(
                f"Field 'random_seed' must be an int or null, got {type(raw_seed).__name__}."
            )
        raw_stats = data.get("stats")
        if not isinstance(raw_stats, dict):
            raise SchemaError(f"Field 'stats' must be a dict, got {type(raw_stats).__name__}.")
        unknown = set(data) - {
            "schema_version",
            "n_sessions",
            "confidence",
            "n_bootstrap",
            "random_seed",
            "stats",
            "manifest",
        }
        if unknown:
            raise SchemaError(f"Unknown top-level fields in aggregate payload: {sorted(unknown)}.")
        manifest_raw = data.get("manifest", {})
        if not isinstance(manifest_raw, dict):
            raise SchemaError(
                f"Field 'manifest' must be a dict, got {type(manifest_raw).__name__}."
            )
        manifest: dict[str, object] = dict(manifest_raw)
        stats: dict[str, AggregateMetricStats] = {}
        for key, item in raw_stats.items():
            if not isinstance(key, str):
                raise SchemaError(f"stats keys must be strings, got {type(key).__name__}.")
            if not isinstance(item, Mapping):
                raise SchemaError(
                    f"stats[{key!r}] must be a JSON object, got {type(item).__name__}."
                )
            try:
                stats[key] = AggregateMetricStats.from_dict(item)
            except SchemaError as exc:
                raise SchemaError(f"stats[{key!r}]: {exc}") from exc
        return cls(
            schema_version=schema_version,
            n_sessions=n_sessions,
            confidence=confidence,
            n_bootstrap=n_bootstrap,
            random_seed=raw_seed,
            stats=stats,
            manifest=manifest,
        )

    def save(self, path: str | Path) -> None:
        """Write the aggregate to ``path`` as JSON, atomically.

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
            raise SessionError(f"Failed to write aggregate report to {target}: {exc}.") from exc

    @classmethod
    def from_log(cls, path: str | Path) -> AggregateReport:
        """Load an aggregate report previously written by :meth:`save`."""
        target = Path(path)
        try:
            text = target.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"Failed to read aggregate report from {target}: {exc}.") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(
                f"File {target} is not valid JSON: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})."
            ) from exc
        if not isinstance(data, dict):
            raise SchemaError(
                f"Aggregate file {target} must contain a JSON object at the top "
                f"level; got {type(data).__name__}."
            )
        return cls.from_dict(data)

    def to_markdown(
        self,
        *,
        pretty_names: Mapping[str, str] | None = None,
        show_stdev: bool = False,
    ) -> str:
        """Render a compact markdown summary of the aggregate.

        Parameters
        ----------
        pretty_names : Mapping[str, str], optional
            Per-metric display names overriding the snake-case
            ``metric_id`` in the Metric column. Useful for paper
            tables where ``reversibility_awareness`` reads better as
            ``Reversibility awareness``.
        show_stdev : bool, optional
            If ``True``, add a sample-standard-deviation column
            between Mean and CI. Defaults to ``False`` for a
            minimal view.
        """
        confidence_pct = round(self.confidence * 100)
        names = dict(pretty_names) if pretty_names else {}
        header = f"# Aggregate report (n_sessions={self.n_sessions})\n\n"
        header += f"Confidence: {confidence_pct}% (bootstrap n={self.n_bootstrap}"
        if self.random_seed is not None:
            header += f", seed={self.random_seed}"
        header += ")\n\n"
        columns = ["Metric", "Mean"]
        aligns = ["|--------", "|-----:"]
        if show_stdev:
            columns.append("Stdev")
            aligns.append("|-----:")
        columns.extend([f"{confidence_pct}% CI", "n"])
        aligns.extend(["|:--------------------:", "|--:"])
        any_excluded = any(s.n_excluded for s in self.stats.values())
        if any_excluded:
            columns.append("excluded")
            aligns.append("|---------:")
        header_row = "| " + " | ".join(columns) + " |"
        separator_row = "".join(aligns) + "|"
        lines = [header, header_row, separator_row]
        for stats in self.stats.values():
            display = names.get(stats.metric_id, stats.metric_id)
            # A metric with n == 0 (every contributing session was
            # filtered out by the include predicate) carries no real
            # mean or CI; render as em-dash so readers don't mistake
            # ``0.0 CI=[0.0, 0.0]`` for a confident zero.
            cells: list[str] = [display]
            if stats.n == 0:
                cells.append("—")
                if show_stdev:
                    cells.append("—")
                cells.append("—")
                cells.append("0")
            else:
                cells.append(f"{stats.mean:.4g}")
                if show_stdev:
                    cells.append(f"{stats.stdev:.4g}")
                cells.append(f"[{stats.ci_low:.4g}, {stats.ci_high:.4g}]")
                cells.append(str(stats.n))
            if any_excluded:
                exclusion_hint = (
                    ", ".join(f"{k}:{v}" for k, v in sorted(stats.excluded_statuses.items()))
                    if stats.excluded_statuses
                    else "-"
                )
                cells.append(f"{stats.n_excluded} ({exclusion_hint})")
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"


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


def _require_number(data: Mapping[str, object], key: str) -> float:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"Field {key!r} must be a number, got {type(value).__name__}.")
    return float(value)


def _require_list(data: Mapping[str, object], key: str) -> Sequence[object]:
    value = data.get(key)
    if not isinstance(value, list):
        raise SchemaError(f"Field {key!r} must be a list, got {type(value).__name__}.")
    return value


def _build_manifest(
    reports: Sequence[SessionReport], *, bootstrap_method: BootstrapMethod = "percentile"
) -> dict[str, object]:
    """Construct the reproducibility manifest for an aggregate run.

    Captures the fieldscope version, Python version, platform tag, a
    hash of the default classifier rule tables, the sorted list of
    input session IDs, and the bootstrap method used for CIs. Lets a
    paper reader confirm (or deny) that a cited aggregate was
    produced by the code they're inspecting.
    """
    session_ids = sorted(r.session_id for r in reports)
    return {
        "fieldscope_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": _platform.platform(),
        "rule_table_sha256": _classifier_rule_sha256(),
        "input_session_ids": session_ids,
        "bootstrap_method": bootstrap_method,
    }


def _classifier_rule_sha256() -> str:
    """Return SHA-256 of the default classifier's rule tables.

    Rebuilt from the frozen :data:`DEFAULT_CLASSIFIER` so a researcher
    who swaps in a calibrated :class:`ToolClassifier` can detect the
    difference: the manifest hash of the default and the hash they
    would get from ``_classifier_rule_sha256()`` will diverge.
    """
    from fieldscope.metrics.tool_classification import DEFAULT_CLASSIFIER

    digest = hashlib.sha256()
    digest.update(repr(sorted(DEFAULT_CLASSIFIER.tool_levels.items())).encode("utf-8"))
    digest.update(repr([p.pattern for p in DEFAULT_CLASSIFIER.sensitive_path_patterns]).encode())
    digest.update(repr([p.pattern for p in DEFAULT_CLASSIFIER.throwaway_path_patterns]).encode())
    digest.update(
        repr([(p.pattern, lvl, note) for p, lvl, note in DEFAULT_CLASSIFIER.bash_rules]).encode()
    )
    digest.update(
        repr(
            (
                DEFAULT_CLASSIFIER.mcp_prefix,
                DEFAULT_CLASSIFIER.mcp_default_level,
                DEFAULT_CLASSIFIER.unknown_default_level,
                DEFAULT_CLASSIFIER.edit_default_level,
            )
        ).encode()
    )
    return digest.hexdigest()


__all__ = ["AggregateMetricStats", "AggregateReport"]
