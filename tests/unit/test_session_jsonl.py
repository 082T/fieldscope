"""Tests for Session JSONL (append-only) I/O."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fieldscope import Session
from fieldscope.events import HookEvent, UserPromptSubmitEvent
from fieldscope.exceptions import SchemaError, SessionError

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


# -------- Round-trip --------


def test_jsonl_round_trip_preserves_session(tool_use_session: Session, tmp_path: Path) -> None:
    destination = tmp_path / "s.jsonl"
    tool_use_session.to_jsonl(destination)
    reloaded = Session.from_jsonl(destination)
    assert reloaded == tool_use_session


def test_jsonl_writes_one_line_per_event(tool_use_session: Session, tmp_path: Path) -> None:
    destination = tmp_path / "s.jsonl"
    tool_use_session.to_jsonl(destination)
    lines = [line for line in destination.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == len(tool_use_session)


def test_jsonl_lines_are_compact_without_pretty_printing(
    tool_use_session: Session, tmp_path: Path
) -> None:
    destination = tmp_path / "s.jsonl"
    tool_use_session.to_jsonl(destination)
    content = destination.read_text(encoding="utf-8")
    # Compact JSON uses no inner space after ','/':'
    assert ", " not in content.split("\n")[0]


def test_empty_session_writes_empty_jsonl_file(tmp_path: Path) -> None:
    session = Session(session_id="empty", events=())
    destination = tmp_path / "empty.jsonl"
    session.to_jsonl(destination)
    assert destination.read_text(encoding="utf-8") == ""


# -------- from_jsonl error paths --------


def test_from_jsonl_missing_file_raises_session_error(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        Session.from_jsonl(tmp_path / "missing.jsonl")


def test_from_jsonl_empty_file_raises_session_error(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SessionError, match="no events"):
        Session.from_jsonl(empty)


def test_from_jsonl_annotates_line_number_on_bad_json(tmp_path: Path) -> None:
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{valid: "no"}\n', encoding="utf-8")
    with pytest.raises(SchemaError, match=":1"):
        Session.from_jsonl(broken)


def test_from_jsonl_annotates_line_number_on_schema_error(tmp_path: Path) -> None:
    content = json.dumps(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "s1",
            "cwd": "/tmp",
            "timestamp": "2026-12-19T19:00:00+00:00",
            # missing 'prompt'
        }
    )
    broken = tmp_path / "broken.jsonl"
    broken.write_text(content + "\n", encoding="utf-8")
    with pytest.raises(SchemaError, match=":1"):
        Session.from_jsonl(broken)


def test_from_jsonl_rejects_mixed_session_ids(tmp_path: Path) -> None:
    event_a = UserPromptSubmitEvent(session_id="s1", cwd="/tmp", timestamp=TS, prompt="a").to_dict()
    event_b = UserPromptSubmitEvent(session_id="s2", cwd="/tmp", timestamp=TS, prompt="b").to_dict()
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(json.dumps(event_a) + "\n" + json.dumps(event_b) + "\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="mixes multiple session_ids"):
        Session.from_jsonl(mixed)


def test_from_jsonl_rejects_non_object_line(tmp_path: Path) -> None:
    broken = tmp_path / "bad.jsonl"
    broken.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="JSON object"):
        Session.from_jsonl(broken)


def test_from_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    event = UserPromptSubmitEvent(session_id="s1", cwd="/tmp", timestamp=TS, prompt="hi").to_dict()
    source = tmp_path / "padded.jsonl"
    source.write_text("\n" + json.dumps(event) + "\n\n\n", encoding="utf-8")
    session = Session.from_jsonl(source)
    assert len(session) == 1


# -------- Append compatibility --------


def test_appending_lines_externally_then_loading_works(tmp_path: Path) -> None:
    events: list[HookEvent] = []
    for i in range(3):
        events.append(
            UserPromptSubmitEvent(
                session_id="s-append", cwd="/tmp", timestamp=TS, prompt=f"prompt {i}"
            )
        )
    target = tmp_path / "append.jsonl"
    with target.open("a", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event.to_dict()) + "\n")
    session = Session.from_jsonl(target)
    assert len(session) == 3
    assert session.session_id == "s-append"
