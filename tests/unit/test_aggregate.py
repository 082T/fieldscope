"""Tests for AggregateReport and AggregateMetricStats."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fieldscope import (
    AggregateMetricStats,
    AggregateReport,
    Session,
    SessionReport,
)
from fieldscope.exceptions import SchemaError, SessionError, SessionVersionError
from fieldscope.metrics import Metric, MetricResult, ReversibilityAwareness


class _ConstantMetric(Metric):
    """Returns the configured value on every call — for predictable aggregates."""

    metric_id = "constant"

    def __init__(self, *, value: float) -> None:
        self._value = value

    def score(self, session: Session) -> MetricResult:
        return MetricResult(metric_id=self.metric_id, value=self._value)


def _report(session_id: str, value: float) -> SessionReport:
    session = Session(session_id=session_id, events=())
    return SessionReport.compute(session, metrics=[_ConstantMetric(value=value)])


# -------- compute --------


def test_compute_over_empty_report_list() -> None:
    aggregate = AggregateReport.compute([])
    assert aggregate.n_sessions == 0
    assert len(aggregate) == 0


def test_compute_summarizes_per_metric() -> None:
    reports = [_report(f"s{i}", v) for i, v in enumerate([0.0, 0.5, 1.0])]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    stats = aggregate.get("constant")
    assert stats.n == 3
    assert stats.mean == pytest.approx(0.5)
    assert stats.median == pytest.approx(0.5)
    assert stats.values == (0.0, 0.5, 1.0)


def test_compute_handles_single_report() -> None:
    aggregate = AggregateReport.compute([_report("s1", 0.7)], random_seed=0)
    stats = aggregate.get("constant")
    assert stats.n == 1
    assert stats.mean == 0.7
    assert stats.stdev == 0.0
    assert stats.ci_low == stats.ci_high == 0.7


def test_compute_handles_heterogeneous_metrics() -> None:
    # Two reports with different metric sets: aggregates independently per metric.
    # Pass through all results (including unmeasurable ones) so we can see both
    # metrics show up in the output.
    session = Session(session_id="s1", events=())
    r1 = SessionReport.compute(
        session, metrics=[_ConstantMetric(value=1.0), ReversibilityAwareness()]
    )
    r2 = SessionReport(
        session_id="s2",
        results=(MetricResult(metric_id="constant", value=3.0),),
    )
    aggregate = AggregateReport.compute([r1, r2], random_seed=0, include_predicate=lambda _: True)
    assert aggregate.get("constant").n == 2
    assert aggregate.get("reversibility_awareness").n == 1


def test_compute_filters_non_ok_statuses_by_default() -> None:
    # Mix an "ok" result with an "unmeasurable" one.
    ok = SessionReport(
        session_id="s1",
        results=(MetricResult(metric_id="x", value=0.7, details={"status": "ok"}),),
    )
    unmeasurable = SessionReport(
        session_id="s2",
        results=(
            MetricResult(
                metric_id="x",
                value=0.0,
                details={"status": "no_transcript"},
            ),
        ),
    )
    aggregate = AggregateReport.compute([ok, unmeasurable], random_seed=0)
    stats = aggregate.get("x")
    assert stats.n == 1
    assert stats.n_excluded == 1
    assert stats.excluded_statuses == {"no_transcript": 1}
    assert stats.mean == pytest.approx(0.7)


def test_compute_results_without_status_treated_as_ok() -> None:
    bare = SessionReport(
        session_id="s1",
        results=(MetricResult(metric_id="x", value=0.3),),
    )
    aggregate = AggregateReport.compute([bare], random_seed=0)
    assert aggregate.get("x").n == 1


def test_include_predicate_can_pass_everything() -> None:
    unmeasurable = SessionReport(
        session_id="s1",
        results=(MetricResult(metric_id="x", value=0.0, details={"status": "no_intent"}),),
    )
    aggregate = AggregateReport.compute(
        [unmeasurable], random_seed=0, include_predicate=lambda _: True
    )
    assert aggregate.get("x").n == 1
    assert aggregate.get("x").n_excluded == 0


def test_compute_records_bootstrap_config() -> None:
    aggregate = AggregateReport.compute(
        [_report("s1", 0.0), _report("s2", 1.0)],
        confidence=0.9,
        n_bootstrap=250,
        random_seed=42,
    )
    assert aggregate.confidence == 0.9
    assert aggregate.n_bootstrap == 250
    assert aggregate.random_seed == 42
    stats = aggregate.get("constant")
    assert stats.confidence == 0.9


# -------- get / iter / len --------


def test_get_raises_key_error_on_unknown_metric() -> None:
    aggregate = AggregateReport.compute([])
    with pytest.raises(KeyError, match="constant"):
        aggregate.get("constant")


def test_iter_yields_each_stats_object() -> None:
    reports = [_report(f"s{i}", float(i)) for i in range(4)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    assert [s.metric_id for s in aggregate] == ["constant"]


# -------- Round-trip --------


def test_compute_populates_manifest() -> None:
    # Manifest should carry fieldscope version, python version,
    # platform, a classifier rule-table hash, and the sorted list of
    # input session IDs so a reader can verify the exact code that
    # produced any cited aggregate.
    reports = [_report("s-b", 0.3), _report("s-a", 0.7)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    manifest = aggregate.manifest
    assert "fieldscope_version" in manifest
    assert "python_version" in manifest
    assert "platform" in manifest
    rule_hash = manifest["rule_table_sha256"]
    assert isinstance(rule_hash, str) and len(rule_hash) == 64
    assert manifest["input_session_ids"] == ["s-a", "s-b"]
    # bootstrap method is captured so paper readers can tell whether
    # the cited CIs came from raw percentiles or BCa.
    assert manifest["bootstrap_method"] == "percentile"


def test_compute_records_bca_method_in_manifest() -> None:
    # Choosing bootstrap_method="bca" should flow into the aggregate's
    # manifest so a paper reader can reproduce the CI exactly.
    reports = [_report(f"s{i}", 0.5 + 0.01 * i) for i in range(10)]
    aggregate = AggregateReport.compute(reports, random_seed=0, bootstrap_method="bca")
    assert aggregate.manifest["bootstrap_method"] == "bca"


def test_manifest_round_trips_through_from_dict() -> None:
    reports = [_report("s1", 0.5), _report("s2", 0.5)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    reconstructed = AggregateReport.from_dict(aggregate.to_dict())
    assert reconstructed.manifest == aggregate.manifest


def test_manifest_defaults_to_empty_for_older_payloads() -> None:
    # Reports written before the manifest field existed must still
    # load (backwards compatible with absent "manifest" key).
    aggregate = AggregateReport.from_dict(
        {
            "schema_version": 1,
            "n_sessions": 0,
            "confidence": 0.95,
            "n_bootstrap": 1000,
            "random_seed": None,
            "stats": {},
        }
    )
    assert aggregate.manifest == {}


def test_to_dict_from_dict_round_trip() -> None:
    reports = [_report(f"s{i}", float(i) / 4) for i in range(5)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    reconstructed = AggregateReport.from_dict(aggregate.to_dict())
    assert reconstructed == aggregate


def test_save_from_log_round_trip(tmp_path: Path) -> None:
    reports = [_report(f"s{i}", float(i)) for i in range(3)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    destination = tmp_path / "aggregate.json"
    aggregate.save(destination)
    reloaded = AggregateReport.from_log(destination)
    assert reloaded == aggregate


def test_aggregate_metric_stats_from_dict_rejects_unknown_fields() -> None:
    # Schema consistency with the outer AggregateReport.from_dict:
    # a payload written by a future fieldscope with an added
    # per-metric field (e.g. bca_ci) must fail loudly here too.
    with pytest.raises(SchemaError, match="Unknown fields"):
        AggregateMetricStats.from_dict(
            {
                "metric_id": "x",
                "n": 0,
                "mean": 0.0,
                "median": 0.0,
                "stdev": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "confidence": 0.95,
                "values": [],
                "unknown_future_field": 1,
            }
        )


def test_aggregate_metric_stats_rejects_non_numeric_value_in_values() -> None:
    with pytest.raises(SchemaError, match="values\\[1\\]"):
        AggregateMetricStats.from_dict(
            {
                "metric_id": "x",
                "n": 2,
                "mean": 0.5,
                "median": 0.5,
                "stdev": 0.0,
                "ci_low": 0.5,
                "ci_high": 0.5,
                "confidence": 0.95,
                "values": [0.5, "not a number"],
            }
        )


def test_from_dict_rejects_non_mapping_stats_entry() -> None:
    with pytest.raises(SchemaError, match="JSON object"):
        AggregateReport.from_dict(
            {
                "schema_version": 1,
                "n_sessions": 0,
                "confidence": 0.95,
                "n_bootstrap": 1000,
                "random_seed": None,
                "stats": {"x": "not a dict"},
            }
        )


def test_aggregate_metric_stats_round_trip_independently() -> None:
    stats = AggregateMetricStats(
        metric_id="x",
        n=3,
        mean=0.5,
        median=0.5,
        stdev=0.1,
        ci_low=0.4,
        ci_high=0.6,
        confidence=0.95,
        values=(0.4, 0.5, 0.6),
    )
    assert AggregateMetricStats.from_dict(stats.to_dict()) == stats


# -------- Schema version guard --------


def test_future_schema_version_rejected() -> None:
    with pytest.raises(SessionVersionError, match="schema_version"):
        AggregateReport(
            n_sessions=0,
            confidence=0.95,
            n_bootstrap=1000,
            random_seed=None,
            stats={},
            schema_version=AggregateReport.SCHEMA_VERSION + 1,
        )


# -------- Error paths --------


def test_from_dict_rejects_unknown_top_level_field() -> None:
    with pytest.raises(SchemaError, match="Unknown top-level"):
        AggregateReport.from_dict(
            {
                "schema_version": 1,
                "n_sessions": 0,
                "confidence": 0.95,
                "n_bootstrap": 1000,
                "random_seed": None,
                "stats": {},
                "mystery": 1,
            }
        )


def test_from_dict_rejects_non_dict_stats() -> None:
    with pytest.raises(SchemaError, match="stats"):
        AggregateReport.from_dict(
            {
                "schema_version": 1,
                "n_sessions": 0,
                "confidence": 0.95,
                "n_bootstrap": 1000,
                "random_seed": None,
                "stats": [],
            }
        )


def test_from_dict_annotates_bad_stats_entry() -> None:
    with pytest.raises(SchemaError, match="stats\\['bad'\\]"):
        AggregateReport.from_dict(
            {
                "schema_version": 1,
                "n_sessions": 0,
                "confidence": 0.95,
                "n_bootstrap": 1000,
                "random_seed": None,
                "stats": {"bad": {"metric_id": "bad"}},  # missing fields
            }
        )


def test_from_dict_rejects_non_int_random_seed() -> None:
    with pytest.raises(SchemaError, match="random_seed"):
        AggregateReport.from_dict(
            {
                "schema_version": 1,
                "n_sessions": 0,
                "confidence": 0.95,
                "n_bootstrap": 1000,
                "random_seed": "not an int",
                "stats": {},
            }
        )


def test_from_log_missing_file_raises_session_error(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        AggregateReport.from_log(tmp_path / "missing.json")


def test_from_log_invalid_json_raises_schema_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("not json", encoding="utf-8")
    with pytest.raises(SchemaError, match="not valid JSON"):
        AggregateReport.from_log(broken)


def test_from_log_non_object_json_raises_schema_error(tmp_path: Path) -> None:
    broken = tmp_path / "list.json"
    broken.write_text("[]", encoding="utf-8")
    with pytest.raises(SchemaError, match="top level"):
        AggregateReport.from_log(broken)


# -------- to_markdown --------


def test_markdown_has_overview_header_and_ci_table() -> None:
    reports = [_report(f"s{i}", float(i) / 4) for i in range(5)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    md = aggregate.to_markdown()
    assert "Aggregate report" in md
    assert "95% CI" in md
    assert "constant" in md


def test_markdown_shows_seed_when_set() -> None:
    reports = [_report(f"s{i}", 0.5) for i in range(2)]
    aggregate = AggregateReport.compute(reports, random_seed=42)
    assert "seed=42" in aggregate.to_markdown()


def test_markdown_omits_seed_when_none() -> None:
    reports = [_report(f"s{i}", 0.5) for i in range(2)]
    aggregate = AggregateReport.compute(reports)
    assert "seed=" not in aggregate.to_markdown()


def test_value_ranges_clamp_boundary_ci() -> None:
    # A boundary-piled sample (all values at 0.0) over a bounded
    # metric can produce a slightly negative CI low under certain
    # bootstrap resamplings; clamping keeps the interval inside the
    # declared [0, 1] range.
    reports = [
        SessionReport(
            session_id=f"s{i}",
            results=(MetricResult(metric_id="bounded", value=0.0),),
        )
        for i in range(5)
    ]
    aggregate = AggregateReport.compute(
        reports,
        random_seed=0,
        value_ranges={"bounded": (0.0, 1.0)},
    )
    stats = aggregate.get("bounded")
    assert 0.0 <= stats.ci_low <= stats.ci_high <= 1.0


def test_value_ranges_absent_leaves_ci_unclamped() -> None:
    # The absence of a value_range for a metric should preserve the
    # raw bootstrap CI — clamping is strictly opt-in.
    reports = [
        SessionReport(
            session_id=f"s{i}",
            results=(MetricResult(metric_id="unbounded", value=float(i) * 10),),
        )
        for i in range(5)
    ]
    # Pass value_ranges that does NOT include "unbounded".
    aggregate = AggregateReport.compute(reports, random_seed=0, value_ranges={})
    stats = aggregate.get("unbounded")
    # No clamping to [0, 1] — raw CI reflects the true sample range.
    assert stats.ci_high > 1.0


def test_value_ranges_clamp_preserves_bound_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Independently clamping each bound to [lo, hi] can theoretically
    # invert the interval if a future bootstrap implementation ever
    # returns bounds in the wrong order. Verify that the invariant
    # ci_low <= ci_high survives even when a mis-behaving bootstrap
    # feeds the clamping step with inverted inputs.
    def _inverted_bootstrap(
        values: object,
        *,
        confidence: float,
        n_samples: int,
        random_seed: int | None,
        method: str,
    ) -> tuple[float, float]:
        # Return bounds on opposite sides of the clamp range so each
        # independent clamp pushes them to opposite walls.
        return (1.5, -0.5)

    monkeypatch.setattr("fieldscope.aggregate.bootstrap_mean_ci", _inverted_bootstrap)
    reports = [_report(f"s{i}", 0.5) for i in range(3)]
    aggregate = AggregateReport.compute(
        reports,
        random_seed=0,
        value_ranges={"constant": (0.0, 1.0)},
    )
    stats = aggregate.get("constant")
    assert stats.ci_low <= stats.ci_high
    assert stats.ci_low >= 0.0 and stats.ci_high <= 1.0


def test_markdown_pretty_names_override_metric_id() -> None:
    reports = [_report("s1", 0.5), _report("s2", 0.5)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    md = aggregate.to_markdown(pretty_names={"constant": "Constant signal"})
    assert "| Constant signal |" in md
    assert "| constant |" not in md


def test_markdown_show_stdev_adds_column() -> None:
    reports = [_report(f"s{i}", float(i) / 4) for i in range(5)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    default_md = aggregate.to_markdown()
    stdev_md = aggregate.to_markdown(show_stdev=True)
    assert "Stdev" not in default_md
    assert "Stdev" in stdev_md


def test_markdown_renders_zero_n_as_em_dash() -> None:
    # A metric whose every contributing session was filtered out
    # produces n=0; rendering 0.0 / [0.0, 0.0] would read as a
    # confident zero. Em-dashes make the "no data" case obvious.
    unmeasurable = SessionReport(
        session_id="s1",
        results=(MetricResult(metric_id="x", value=0.0, details={"status": "no_transcript"}),),
    )
    aggregate = AggregateReport.compute([unmeasurable], random_seed=0)
    md = aggregate.to_markdown()
    assert "| x | — | — | 0 |" in md
    # The exclusion summary column must still show up because an
    # exclusion happened.
    assert "no_transcript:1" in md


# -------- Save writes valid JSON --------


def test_save_writes_valid_pretty_printed_json(tmp_path: Path) -> None:
    reports = [_report("s1", 0.5), _report("s2", 0.5)]
    aggregate = AggregateReport.compute(reports, random_seed=0)
    destination = tmp_path / "agg.json"
    aggregate.save(destination)
    text = destination.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["n_sessions"] == 2
    assert "\n" in text
