"""Tests for the typed hook event dataclasses in fieldscope.events."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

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
from fieldscope.exceptions import SchemaError

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


# -------- Construction --------


def test_event_construction_sets_discriminator_class_attribute() -> None:
    event = UserPromptSubmitEvent(session_id="s1", cwd="/tmp", timestamp=TS, prompt="hi")
    assert type(event).HOOK_EVENT_NAME == "UserPromptSubmit"


def test_events_are_frozen() -> None:
    event = NotificationEvent(session_id="s1", cwd="/tmp", timestamp=TS, message="done")
    with pytest.raises(AttributeError):
        event.message = "changed"  # type: ignore[misc]


def test_events_use_slots() -> None:
    event = StopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=False)
    assert not hasattr(event, "__dict__")


def test_events_are_not_hashable_because_extras_is_a_dict() -> None:
    # Events carry an ``extras`` dict for forward-compat with unmodeled
    # CC hook fields. Dicts aren't hashable, so events aren't either —
    # this is a deliberate tradeoff.
    event = StopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=False)
    with pytest.raises(TypeError):
        hash(event)


def test_literal_validation_rejects_bad_trigger() -> None:
    with pytest.raises(SchemaError, match="trigger"):
        PreCompactEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            trigger="whenever",  # type: ignore[arg-type]
        )


def test_literal_validation_rejects_bad_source() -> None:
    with pytest.raises(SchemaError, match="source"):
        SessionStartEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            source="booting",  # type: ignore[arg-type]
        )


def test_literal_validation_rejects_bad_reason() -> None:
    with pytest.raises(SchemaError, match="reason"):
        SessionEndEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            reason="shutdown",  # type: ignore[arg-type]
        )


# -------- to_dict / parse_event round-trip --------


@pytest.mark.parametrize(
    "event",
    [
        PreToolUseEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            tool_name="Read",
            tool_input={"file_path": "/tmp/a.py"},
        ),
        PostToolUseEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            tool_name="Bash",
            tool_input={"command": "ls"},
            tool_response="file1\nfile2\n",
        ),
        PostToolUseEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            tool_name="Edit",
            tool_input={"file_path": "/tmp/a.py", "old_string": "x", "new_string": "y"},
            tool_response={"success": True, "lines_changed": 1},
        ),
        UserPromptSubmitEvent(session_id="s1", cwd="/tmp", timestamp=TS, prompt="hello"),
        NotificationEvent(session_id="s1", cwd="/tmp", timestamp=TS, message="ready"),
        StopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=False),
        SubagentStopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=True),
        PreCompactEvent(
            session_id="s1",
            cwd="/tmp",
            timestamp=TS,
            trigger="manual",
            custom_instructions="keep the kill criterion",
        ),
        SessionStartEvent(session_id="s1", cwd="/tmp", timestamp=TS, source="resume"),
        SessionEndEvent(session_id="s1", cwd="/tmp", timestamp=TS, reason="logout"),
    ],
)
def test_round_trip_through_to_dict_and_parse_event(event: HookEvent) -> None:
    reconstructed = parse_event(event.to_dict())
    assert reconstructed == event
    assert type(reconstructed) is type(event)


def test_to_dict_puts_discriminator_first_for_readability() -> None:
    event = StopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=False)
    keys = list(event.to_dict())
    assert keys[0] == "hook_event_name"


def test_to_dict_renders_timestamp_as_iso_8601() -> None:
    event = StopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=False)
    data = event.to_dict()
    assert data["timestamp"] == "2026-12-19T19:00:00+00:00"


# -------- parse_event error paths --------


def test_parse_event_rejects_missing_discriminator() -> None:
    with pytest.raises(SchemaError, match="hook_event_name"):
        parse_event({"session_id": "s1"})


def test_parse_event_rejects_unknown_discriminator() -> None:
    with pytest.raises(SchemaError, match="Unknown hook event name"):
        parse_event(
            {
                "hook_event_name": "FutureEvent",
                "session_id": "s1",
                "cwd": "/tmp",
                "timestamp": "2026-12-19T19:00:00+00:00",
            }
        )


def test_parse_event_preserves_unknown_fields_as_extras_by_default() -> None:
    from fieldscope.exceptions import SchemaWarning

    payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s1",
        "cwd": "/tmp",
        "timestamp": "2026-12-19T19:00:00+00:00",
        "prompt": "hi",
        "mystery_field": 42,
    }
    with pytest.warns(SchemaWarning, match="mystery_field"):
        event = parse_event(payload)
    assert event.extras == {"mystery_field": 42}


def test_parse_event_strict_rejects_unknown_fields() -> None:
    with pytest.raises(SchemaError, match="Unknown fields"):
        parse_event(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s1",
                "cwd": "/tmp",
                "timestamp": "2026-12-19T19:00:00+00:00",
                "prompt": "hi",
                "mystery_field": 42,
            },
            strict=True,
        )


def test_extras_round_trip_through_to_dict_and_parse_event() -> None:
    from fieldscope.exceptions import SchemaWarning

    payload = {
        "hook_event_name": "Stop",
        "session_id": "s1",
        "cwd": "/tmp",
        "timestamp": "2026-12-19T19:00:00+00:00",
        "stop_hook_active": False,
        "future_field": {"nested": [1, 2]},
    }
    with pytest.warns(SchemaWarning):
        event = parse_event(payload)
    emitted = event.to_dict()
    assert emitted["future_field"] == {"nested": [1, 2]}
    with pytest.warns(SchemaWarning):
        reconstructed = parse_event(emitted)
    assert reconstructed == event


def test_parse_event_rejects_missing_required_field() -> None:
    with pytest.raises(SchemaError, match="Invalid payload"):
        parse_event(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "s1",
                "cwd": "/tmp",
                "timestamp": "2026-12-19T19:00:00+00:00",
                # tool_name and tool_input missing
            }
        )


def test_parse_event_rejects_malformed_timestamp() -> None:
    with pytest.raises(SchemaError, match="timestamp"):
        parse_event(
            {
                "hook_event_name": "Stop",
                "session_id": "s1",
                "cwd": "/tmp",
                "timestamp": "yesterday",
                "stop_hook_active": False,
            }
        )


def test_parse_event_rejects_non_string_timestamp() -> None:
    with pytest.raises(SchemaError, match="timestamp"):
        parse_event(
            {
                "hook_event_name": "Stop",
                "session_id": "s1",
                "cwd": "/tmp",
                "timestamp": 1734637200,
                "stop_hook_active": False,
            }
        )
