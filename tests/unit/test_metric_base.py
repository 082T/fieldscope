"""Tests for the Metric ABC and MetricResult dataclass."""

from __future__ import annotations

import pytest

from fieldscope import Session
from fieldscope.exceptions import SchemaError
from fieldscope.metrics.base import Metric, MetricResult

# -------- MetricResult round-trip & validation --------


def test_metric_result_round_trip_with_details() -> None:
    result = MetricResult(
        metric_id="dummy",
        value=1.5,
        details={"count": 3, "label": "example"},
    )
    reconstructed = MetricResult.from_dict(result.to_dict())
    assert reconstructed == result


def test_metric_result_round_trip_without_details() -> None:
    result = MetricResult(metric_id="dummy", value=0.0)
    reconstructed = MetricResult.from_dict(result.to_dict())
    assert reconstructed == result


def test_metric_result_to_dict_returns_independent_copy_of_details() -> None:
    original: dict[str, object] = {"count": 1}
    result = MetricResult(metric_id="d", value=0.0, details=original)
    data = result.to_dict()
    data_details = data["details"]
    assert isinstance(data_details, dict)
    data_details["count"] = 99
    assert original["count"] == 1


def test_metric_result_from_dict_rejects_missing_metric_id() -> None:
    with pytest.raises(SchemaError, match="metric_id"):
        MetricResult.from_dict({"value": 1.0})


def test_metric_result_from_dict_rejects_non_numeric_value() -> None:
    with pytest.raises(SchemaError, match="value"):
        MetricResult.from_dict({"metric_id": "d", "value": "high"})


def test_metric_result_from_dict_rejects_bool_as_value() -> None:
    with pytest.raises(SchemaError, match="value"):
        MetricResult.from_dict({"metric_id": "d", "value": True})


def test_metric_result_from_dict_rejects_non_dict_details() -> None:
    with pytest.raises(SchemaError, match="details"):
        MetricResult.from_dict({"metric_id": "d", "value": 1.0, "details": "not a dict"})


def test_metric_result_from_dict_accepts_int_value_and_coerces_to_float() -> None:
    result = MetricResult.from_dict({"metric_id": "d", "value": 2})
    assert isinstance(result.value, float)
    assert result.value == 2.0


# -------- Metric ABC behavior --------


def test_cannot_instantiate_abstract_metric_directly() -> None:
    with pytest.raises(TypeError):
        Metric()  # type: ignore[abstract]


def test_subclass_with_score_can_be_instantiated_and_called(
    tool_use_session: Session,
) -> None:
    class ToolCallCount(Metric):
        metric_id = "tool_call_count"

        def score(self, session: Session) -> MetricResult:
            return MetricResult(
                metric_id=self.metric_id,
                value=float(len(session)),
            )

    metric = ToolCallCount()
    result = metric.score(tool_use_session)
    assert result.metric_id == "tool_call_count"
    assert result.value == float(len(tool_use_session))


def test_name_property_defaults_to_class_name() -> None:
    class ExampleMetric(Metric):
        metric_id = "example"

        def score(self, session: Session) -> MetricResult:
            return MetricResult(metric_id=self.metric_id, value=0.0)

    assert ExampleMetric().name == "ExampleMetric"


def test_name_property_can_be_overridden_as_property() -> None:
    class CustomNameMetric(Metric):
        metric_id = "custom"

        @property
        def name(self) -> str:
            return "Custom Display Name"

        def score(self, session: Session) -> MetricResult:
            return MetricResult(metric_id=self.metric_id, value=0.0)

    assert CustomNameMetric().name == "Custom Display Name"


# -------- value_range + collect_value_ranges --------


def test_metric_base_value_range_defaults_to_none() -> None:
    assert Metric.value_range is None


def test_bundled_metrics_declare_unit_interval_value_range() -> None:
    from fieldscope.metrics import (
        CorrectionCascade,
        ReversibilityAwareness,
        ScopeDrift,
        SilentAssumption,
    )

    for cls in (ReversibilityAwareness, CorrectionCascade, ScopeDrift, SilentAssumption):
        assert cls.value_range == (0.0, 1.0), f"{cls.__name__} should declare [0,1]"


def test_collect_value_ranges_skips_unbounded_metrics() -> None:
    from fieldscope.metrics import ReversibilityAwareness, collect_value_ranges

    class Unbounded(Metric):
        metric_id = "unbounded_example"

        def score(self, session: Session) -> MetricResult:
            return MetricResult(metric_id=self.metric_id, value=0.0)

    ranges = collect_value_ranges([ReversibilityAwareness(), Unbounded()])
    assert ranges == {"reversibility_awareness": (0.0, 1.0)}


def test_collect_value_ranges_accepts_classes_or_instances() -> None:
    from fieldscope.metrics import ReversibilityAwareness, collect_value_ranges

    from_class = collect_value_ranges([ReversibilityAwareness])
    from_instance = collect_value_ranges([ReversibilityAwareness()])
    assert from_class == from_instance
