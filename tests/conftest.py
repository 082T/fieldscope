"""Shared pytest fixtures for the fieldscope test suite."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fieldscope.events import (
    HookEvent,
    PostToolUseEvent,
    PreToolUseEvent,
    SessionEndEvent,
    SessionStartEvent,
    UserPromptSubmitEvent,
)
from fieldscope.session import Session

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def ts() -> datetime:
    return datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


@pytest.fixture
def tool_use_session(ts: datetime) -> Session:
    events: tuple[HookEvent, ...] = (
        SessionStartEvent(
            session_id="s1",
            cwd="/tmp/project",
            timestamp=ts,
            source="startup",
        ),
        UserPromptSubmitEvent(
            session_id="s1",
            cwd="/tmp/project",
            timestamp=ts,
            prompt="read README.md",
        ),
        PreToolUseEvent(
            session_id="s1",
            cwd="/tmp/project",
            timestamp=ts,
            tool_name="Read",
            tool_input={"file_path": "/tmp/project/README.md"},
        ),
        PostToolUseEvent(
            session_id="s1",
            cwd="/tmp/project",
            timestamp=ts,
            tool_name="Read",
            tool_input={"file_path": "/tmp/project/README.md"},
            tool_response="# fieldscope",
        ),
        SessionEndEvent(
            session_id="s1",
            cwd="/tmp/project",
            timestamp=ts,
            reason="prompt_input_exit",
        ),
    )
    return Session(session_id="s1", events=events)
