"""Property-based round-trip tests for the fieldscope data model.

Every serializable value should survive a trip through its on-disk
representation unchanged. These tests are the invariant counterpart to
the example-based tests under ``tests/unit/``: if hypothesis can find
a case that breaks round-trip, something is wrong with the schema.
"""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from hypothesis import given, settings
from hypothesis import strategies as st

from fieldscope import (
    AggregateReport,
    Session,
    SessionReport,
)
from fieldscope.events import (
    HookEvent,
    NotificationEvent,
    PostToolUseEvent,
    PreCompactEvent,
    PreToolUseEvent,
    SessionEndEvent,
    SessionStartEvent,
    StopEvent,
    SubagentStopEvent,
    UserPromptSubmitEvent,
    parse_event,
)
from fieldscope.metrics.base import MetricResult

SESSION_IDS: Final = st.text(
    min_size=1, max_size=20, alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_"
)
CWDS: Final = st.sampled_from(["/tmp", "/home/user/project", "/var/lib/data", "C:\\project"])
TIMESTAMPS: Final = st.datetimes(
    min_value=datetime(2020, 1, 1),
    max_value=datetime(2030, 1, 1),
    timezones=st.just(UTC),
)
TRANSCRIPT_PATHS: Final = st.one_of(
    st.none(),
    st.sampled_from(["/transcripts/a.jsonl", "/transcripts/b.jsonl"]),
)
TOOL_NAMES: Final = st.sampled_from(
    ["Read", "Edit", "Write", "Bash", "Grep", "Glob", "WebFetch", "mcp__custom__tool"]
)
# dict[str, object] whose values survive JSON round-trip losslessly
JSON_VALUES: Final = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(10**9), max_value=10**9),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(max_size=50),
)
JSON_DICTS: Final = st.dictionaries(
    st.text(min_size=1, max_size=10, alphabet="abcdefghijklmnop_"),
    JSON_VALUES,
    max_size=5,
)


@st.composite
def event_strategy(draw: st.DrawFn, session_id: str) -> HookEvent:
    """Draw a random hook event sharing ``session_id``."""
    common = {
        "session_id": session_id,
        "cwd": draw(CWDS),
        "timestamp": draw(TIMESTAMPS),
        "transcript_path": draw(TRANSCRIPT_PATHS),
    }
    kind = draw(
        st.sampled_from(
            [
                "pre_tool",
                "post_tool",
                "ups",
                "notif",
                "stop",
                "subagent_stop",
                "pre_compact",
                "session_start",
                "session_end",
            ]
        )
    )
    if kind == "pre_tool":
        return PreToolUseEvent(**common, tool_name=draw(TOOL_NAMES), tool_input=draw(JSON_DICTS))
    if kind == "post_tool":
        return PostToolUseEvent(
            **common,
            tool_name=draw(TOOL_NAMES),
            tool_input=draw(JSON_DICTS),
            tool_response=draw(st.one_of(st.none(), st.text(max_size=50), JSON_DICTS)),
        )
    if kind == "ups":
        return UserPromptSubmitEvent(**common, prompt=draw(st.text(max_size=200)))
    if kind == "notif":
        return NotificationEvent(**common, message=draw(st.text(max_size=200)))
    if kind == "stop":
        return StopEvent(**common, stop_hook_active=draw(st.booleans()))
    if kind == "subagent_stop":
        return SubagentStopEvent(**common, stop_hook_active=draw(st.booleans()))
    if kind == "pre_compact":
        return PreCompactEvent(
            **common,
            trigger=draw(st.sampled_from(["manual", "auto"])),
            custom_instructions=draw(st.one_of(st.none(), st.text(max_size=100))),
        )
    if kind == "session_start":
        return SessionStartEvent(
            **common, source=draw(st.sampled_from(["startup", "resume", "clear", "compact"]))
        )
    return SessionEndEvent(
        **common,
        reason=draw(st.sampled_from(["clear", "logout", "prompt_input_exit", "other"])),
    )


@st.composite
def session_strategy(draw: st.DrawFn) -> Session:
    """Draw a Session with 0-10 events sharing a single session_id."""
    sid = draw(SESSION_IDS)
    events = draw(st.lists(event_strategy(session_id=sid), max_size=10))
    return Session(session_id=sid, events=tuple(events))


# -------- Event round-trip --------


@given(event_strategy(session_id="fixed-id"))
@settings(max_examples=100, deadline=None)
def test_event_round_trips_through_parse_event(event: HookEvent) -> None:
    assert parse_event(event.to_dict()) == event


# -------- Session JSON + JSONL round-trip --------


@given(session_strategy())
@settings(max_examples=50, deadline=None)
def test_session_json_round_trip(session: Session) -> None:
    assert Session.from_dict(session.to_dict()) == session


@given(session_strategy().filter(lambda s: len(s) > 0))
@settings(max_examples=50, deadline=None)
def test_session_jsonl_round_trip(session: Session) -> None:
    # JSONL has no header, so an empty session cannot round-trip (there
    # are no events to infer session_id from). That lossiness is
    # documented behaviour, so we skip empty sessions here.
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "s.jsonl"
        session.to_jsonl(target)
        assert Session.from_jsonl(target) == session


# -------- MetricResult round-trip --------


@st.composite
def metric_result_strategy(draw: st.DrawFn) -> MetricResult:
    return MetricResult(
        metric_id=draw(st.text(min_size=1, max_size=30)),
        value=draw(st.floats(allow_nan=False, allow_infinity=False, width=32)),
        details=draw(JSON_DICTS),
    )


@given(metric_result_strategy())
@settings(max_examples=100, deadline=None)
def test_metric_result_round_trip(result: MetricResult) -> None:
    assert MetricResult.from_dict(result.to_dict()) == result


# -------- SessionReport + AggregateReport round-trip --------


@st.composite
def session_report_strategy(draw: st.DrawFn) -> SessionReport:
    sid = draw(SESSION_IDS)
    results = tuple(draw(st.lists(metric_result_strategy(), max_size=3)))
    return SessionReport(session_id=sid, results=results)


@given(session_report_strategy())
@settings(max_examples=50, deadline=None)
def test_session_report_round_trip(report: SessionReport) -> None:
    assert SessionReport.from_dict(report.to_dict()) == report


@given(st.lists(session_report_strategy(), max_size=10))
@settings(max_examples=25, deadline=None)
def test_aggregate_report_round_trip(reports: list[SessionReport]) -> None:
    aggregate = AggregateReport.compute(reports, random_seed=0, n_bootstrap=50)
    assert AggregateReport.from_dict(aggregate.to_dict()) == aggregate
