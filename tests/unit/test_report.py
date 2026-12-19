"""Tests for the SessionReport container and its serialization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fieldscope import Session, SessionReport
from fieldscope.exceptions import SchemaError, SessionError, SessionVersionError
from fieldscope.metrics import Metric, MetricResult, ReversibilityAwareness


class _ConstantMetric(Metric):
    metric_id = "constant"

    def __init__(self, *, value: float, details: dict[str, object] | None = None) -> None:
        self._value = value
        self._details = dict(details) if details else {}

    def score(self, session: Session) -> MetricResult:
        return MetricResult(
            metric_id=self.metric_id,
            value=self._value,
            details=self._details,
        )


# -------- compute --------


def test_compute_runs_each_metric_once(tool_use_session: Session) -> None:
    report = SessionReport.compute(
        tool_use_session,
        metrics=[_ConstantMetric(value=1.0), ReversibilityAwareness()],
    )
    assert len(report) == 2
    assert [r.metric_id for r in report] == ["constant", "reversibility_awareness"]


def test_compute_with_zero_metrics_produces_empty_report(tool_use_session: Session) -> None:
    report = SessionReport.compute(tool_use_session, metrics=[])
    assert len(report) == 0


def test_compute_inherits_session_id(tool_use_session: Session) -> None:
    report = SessionReport.compute(tool_use_session, metrics=[])
    assert report.session_id == tool_use_session.session_id


# -------- get --------


def test_get_returns_matching_result(tool_use_session: Session) -> None:
    report = SessionReport.compute(tool_use_session, metrics=[_ConstantMetric(value=3.0)])
    assert report.get("constant").value == 3.0


def test_get_raises_key_error_on_unknown_metric(tool_use_session: Session) -> None:
    report = SessionReport.compute(tool_use_session, metrics=[])
    with pytest.raises(KeyError, match="constant"):
        report.get("constant")


# -------- Round-trip: to_dict / from_dict / save / from_log --------


def test_to_dict_from_dict_round_trip(tool_use_session: Session) -> None:
    report = SessionReport.compute(
        tool_use_session,
        metrics=[_ConstantMetric(value=1.5, details={"n": 3})],
    )
    reconstructed = SessionReport.from_dict(report.to_dict())
    assert reconstructed == report


def test_save_from_log_round_trip(tool_use_session: Session, tmp_path: Path) -> None:
    report = SessionReport.compute(tool_use_session, metrics=[ReversibilityAwareness()])
    destination = tmp_path / "report.json"
    report.save(destination)
    reloaded = SessionReport.from_log(destination)
    assert reloaded == report


def test_save_writes_pretty_printed_json(tool_use_session: Session, tmp_path: Path) -> None:
    report = SessionReport.compute(tool_use_session, metrics=[])
    destination = tmp_path / "report.json"
    report.save(destination)
    text = destination.read_text(encoding="utf-8")
    assert "\n" in text
    assert json.loads(text)["session_id"] == tool_use_session.session_id


def test_future_schema_version_rejected(tool_use_session: Session) -> None:
    with pytest.raises(SessionVersionError, match="schema_version"):
        SessionReport(
            session_id="s1",
            results=(),
            schema_version=SessionReport.SCHEMA_VERSION + 1,
        )


# -------- from_dict error paths --------


def test_from_dict_rejects_unknown_top_level_fields() -> None:
    with pytest.raises(SchemaError, match="Unknown top-level"):
        SessionReport.from_dict(
            {
                "schema_version": 1,
                "session_id": "s1",
                "results": [],
                "mystery": True,
            }
        )


def test_from_dict_rejects_non_string_session_id() -> None:
    with pytest.raises(SchemaError, match="session_id"):
        SessionReport.from_dict({"schema_version": 1, "session_id": 123, "results": []})


def test_from_dict_rejects_missing_schema_version() -> None:
    with pytest.raises(SchemaError, match="schema_version"):
        SessionReport.from_dict({"session_id": "s1", "results": []})


def test_from_dict_rejects_results_that_are_not_a_list() -> None:
    with pytest.raises(SchemaError, match="results"):
        SessionReport.from_dict({"schema_version": 1, "session_id": "s1", "results": {}})


def test_from_dict_annotates_result_index_on_sub_errors() -> None:
    with pytest.raises(SchemaError, match="results\\[0\\]"):
        SessionReport.from_dict(
            {
                "schema_version": 1,
                "session_id": "s1",
                "results": [{"metric_id": "d"}],  # missing 'value'
            }
        )


def test_from_dict_rejects_result_that_is_not_an_object() -> None:
    with pytest.raises(SchemaError, match="results\\[0\\]"):
        SessionReport.from_dict(
            {"schema_version": 1, "session_id": "s1", "results": ["not a dict"]}
        )


# -------- from_log error paths --------


def test_from_log_raises_session_error_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        SessionReport.from_log(tmp_path / "missing.json")


def test_from_log_raises_schema_error_on_invalid_json(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("not json", encoding="utf-8")
    with pytest.raises(SchemaError, match="not valid JSON"):
        SessionReport.from_log(broken)


def test_from_log_raises_schema_error_on_non_object_json(tmp_path: Path) -> None:
    broken = tmp_path / "list.json"
    broken.write_text("[]", encoding="utf-8")
    with pytest.raises(SchemaError, match="top level"):
        SessionReport.from_log(broken)


# -------- to_markdown --------


def test_to_markdown_has_overview_table_and_per_metric_section(
    tool_use_session: Session,
) -> None:
    report = SessionReport.compute(
        tool_use_session,
        metrics=[ReversibilityAwareness()],
    )
    text = report.to_markdown()
    assert tool_use_session.session_id in text
    assert "reversibility_awareness" in text
    assert "| Metric | Value |" in text
    assert text.endswith("\n")


def test_to_markdown_summarizes_large_detail_lists(
    tool_use_session: Session,
) -> None:
    # Build a report whose details list has > 10 items
    big_list = list(range(42))
    report = SessionReport.compute(
        tool_use_session,
        metrics=[_ConstantMetric(value=0.0, details={"calls": big_list})],
    )
    text = report.to_markdown()
    assert "<42 items>" in text


def test_to_markdown_renders_small_dict_inline(tool_use_session: Session) -> None:
    report = SessionReport.compute(
        tool_use_session,
        metrics=[_ConstantMetric(value=0.0, details={"counts": {"a": 1, "b": 2}})],
    )
    text = report.to_markdown()
    assert '"a": 1' in text
