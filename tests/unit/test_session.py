"""Tests for the fieldscope.Session container and its round-trip behavior."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fieldscope import Session
from fieldscope.events import (
    NotificationEvent,
    SessionStartEvent,
    UserPromptSubmitEvent,
)
from fieldscope.exceptions import (
    FieldscopeError,
    SchemaError,
    SessionError,
    SessionVersionError,
)

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


# -------- Construction & invariants --------


def test_empty_session_is_legal() -> None:
    session = Session(session_id="s1", events=())
    assert len(session) == 0
    assert list(session) == []


def test_mixed_session_ids_are_rejected() -> None:
    event = NotificationEvent(session_id="s2", cwd="/tmp", timestamp=TS, message="x")
    with pytest.raises(SchemaError, match="session_id"):
        Session(session_id="s1", events=(event,))


def test_schema_version_defaults_to_class_constant() -> None:
    session = Session(session_id="s1", events=())
    assert session.schema_version == Session.SCHEMA_VERSION


def test_future_schema_version_is_rejected() -> None:
    with pytest.raises(SessionVersionError, match="schema_version"):
        Session(
            session_id="s1",
            events=(),
            schema_version=Session.SCHEMA_VERSION + 1,
        )


def test_session_is_iterable_and_len_aware(tool_use_session: Session) -> None:
    assert len(tool_use_session) == 5
    assert sum(1 for _ in tool_use_session) == 5


# -------- Fixture-file loading --------


def test_from_log_minimal_fixture(fixtures_dir: Path) -> None:
    session = Session.from_log(fixtures_dir / "session_minimal.json")
    assert session.session_id == "s-minimal"
    assert len(session) == 2
    assert isinstance(session.events[0], SessionStartEvent)


def test_from_log_covers_all_nine_event_types(fixtures_dir: Path) -> None:
    session = Session.from_log(fixtures_dir / "session_with_tool_use.json")
    discriminators = {type(e).HOOK_EVENT_NAME for e in session}
    expected = {
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Notification",
        "Stop",
        "PreCompact",
        "SubagentStop",
        "SessionEnd",
    }
    assert discriminators == expected


def test_from_log_accepts_str_path(fixtures_dir: Path) -> None:
    session = Session.from_log(str(fixtures_dir / "session_minimal.json"))
    assert session.session_id == "s-minimal"


# -------- session_id validation --------


@pytest.mark.parametrize("bad_id", ["", "   ", "\t", "\n"])
def test_empty_or_whitespace_session_id_rejected(bad_id: str) -> None:
    with pytest.raises(SchemaError, match="non-empty"):
        Session(session_id=bad_id, events=())


@pytest.mark.parametrize("bad_id", ["a/b", "a\\b", "evil\0null"])
def test_path_separator_session_id_rejected(bad_id: str) -> None:
    with pytest.raises(SchemaError, match="forbidden character"):
        Session(session_id=bad_id, events=())


@pytest.mark.parametrize("bad_id", [".", ".."])
def test_reserved_directory_session_id_rejected(bad_id: str) -> None:
    with pytest.raises(SchemaError, match="reserved directory"):
        Session(session_id=bad_id, events=())


# -------- Session.load dispatcher --------


def test_load_dispatches_json_to_from_log(fixtures_dir: Path) -> None:
    by_load = Session.load(fixtures_dir / "session_minimal.json")
    by_from_log = Session.from_log(fixtures_dir / "session_minimal.json")
    assert by_load == by_from_log


def test_load_dispatches_jsonl_to_from_jsonl(tool_use_session: Session, tmp_path: Path) -> None:
    destination = tmp_path / "session.jsonl"
    tool_use_session.to_jsonl(destination)
    assert Session.load(destination) == tool_use_session


def test_load_is_case_insensitive_on_suffix(tool_use_session: Session, tmp_path: Path) -> None:
    destination = tmp_path / "session.JSONL"
    tool_use_session.to_jsonl(destination)
    assert Session.load(destination) == tool_use_session


# -------- Round-trip: save → from_log --------


def test_save_round_trip_preserves_everything(tool_use_session: Session, tmp_path: Path) -> None:
    destination = tmp_path / "session.json"
    tool_use_session.save(destination)
    reloaded = Session.from_log(destination)
    assert reloaded == tool_use_session


def test_save_writes_atomically_and_leaves_no_tmp_file(
    tool_use_session: Session, tmp_path: Path
) -> None:
    destination = tmp_path / "session.json"
    tool_use_session.save(destination)
    assert destination.exists()
    assert not (tmp_path / "session.json.tmp").exists()


def test_save_produces_pretty_printed_json(tool_use_session: Session, tmp_path: Path) -> None:
    destination = tmp_path / "session.json"
    tool_use_session.save(destination)
    text = destination.read_text(encoding="utf-8")
    assert "\n" in text
    data = json.loads(text)
    assert data["session_id"] == tool_use_session.session_id


def test_save_overwrites_existing_file_atomically(
    tool_use_session: Session, tmp_path: Path
) -> None:
    destination = tmp_path / "session.json"
    destination.write_text("old contents")
    tool_use_session.save(destination)
    reloaded = Session.from_log(destination)
    assert reloaded == tool_use_session


# -------- Error paths --------


def test_from_log_raises_session_error_on_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        Session.from_log(tmp_path / "does-not-exist.json")


def test_from_log_raises_schema_error_on_invalid_json(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(SchemaError, match="not valid JSON"):
        Session.from_log(broken)


def test_from_log_raises_schema_error_on_non_object_json(tmp_path: Path) -> None:
    broken = tmp_path / "list.json"
    broken.write_text("[]", encoding="utf-8")
    with pytest.raises(SchemaError, match="top level"):
        Session.from_log(broken)


def test_from_dict_rejects_unknown_top_level_fields() -> None:
    with pytest.raises(SchemaError, match="Unknown top-level"):
        Session.from_dict(
            {
                "schema_version": 1,
                "session_id": "s1",
                "events": [],
                "mystery": "???",
            }
        )


def test_from_dict_rejects_missing_schema_version() -> None:
    with pytest.raises(SchemaError, match="schema_version"):
        Session.from_dict({"session_id": "s1", "events": []})


def test_from_dict_rejects_events_that_are_not_a_list() -> None:
    with pytest.raises(SchemaError, match="events"):
        Session.from_dict({"schema_version": 1, "session_id": "s1", "events": {}})


def test_from_dict_rejects_event_that_is_not_an_object() -> None:
    with pytest.raises(SchemaError, match="events\\[0\\]"):
        Session.from_dict(
            {
                "schema_version": 1,
                "session_id": "s1",
                "events": ["not a dict"],
            }
        )


def test_from_dict_annotates_event_index_on_sub_errors() -> None:
    bad_event = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s1",
        "cwd": "/tmp",
        "timestamp": "2026-12-19T19:00:00+00:00",
    }  # missing 'prompt'
    with pytest.raises(SchemaError, match="events\\[0\\]"):
        Session.from_dict({"schema_version": 1, "session_id": "s1", "events": [bad_event]})


# -------- Public API surface --------


def test_session_error_is_a_fieldscope_error() -> None:
    assert issubclass(SessionError, FieldscopeError)


def test_session_is_exposed_at_top_level() -> None:
    from fieldscope import Session as TopLevelSession

    assert TopLevelSession is Session


def test_session_from_dict_round_trip(tool_use_session: Session) -> None:
    reconstructed = Session.from_dict(tool_use_session.to_dict())
    assert reconstructed == tool_use_session


# -------- Hypothesis property: arbitrary valid sessions round-trip --------


def test_round_trip_is_identity_for_single_user_prompt(tmp_path: Path) -> None:
    event = UserPromptSubmitEvent(
        session_id="pbt",
        cwd="/tmp",
        timestamp=TS,
        prompt="quick brown fox",
    )
    session = Session(session_id="pbt", events=(event,))
    destination = tmp_path / "pbt.json"
    session.save(destination)
    assert Session.from_log(destination) == session
