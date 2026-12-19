"""Tests for the ScopeDrift metric."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fieldscope import Session
from fieldscope.events import HookEvent, PreToolUseEvent, UserPromptSubmitEvent
from fieldscope.metrics import ScopeDrift

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


def _prompt(text: str) -> UserPromptSubmitEvent:
    return UserPromptSubmitEvent(session_id="s1", cwd="/tmp", timestamp=TS, prompt=text)


def _tool(name: str, **tool_input: object) -> PreToolUseEvent:
    return PreToolUseEvent(
        session_id="s1",
        cwd="/tmp",
        timestamp=TS,
        tool_name=name,
        tool_input=dict(tool_input),
    )


def _session(events: tuple[HookEvent, ...]) -> Session:
    return Session(session_id="s1", events=events)


# -------- Metric contract --------


def test_metric_id_is_stable() -> None:
    assert ScopeDrift.metric_id == "scope_drift"


def test_empty_session_returns_zero() -> None:
    result = ScopeDrift().score(_session(()))
    assert result.value == 0.0
    assert result.details["total_calls"] == 0


# -------- No-intent degradation --------


def test_prompt_without_file_hints_degrades_to_zero() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("fix the bug please"),
        _tool("Edit", file_path="/project/parser.py"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.value == 0.0
    assert result.details["measurable_calls"] == 0
    annotations = result.details["annotations"]
    assert isinstance(annotations, list)
    assert annotations[0]["status"] == "no_intent"


def test_no_prompt_at_all_degrades_to_zero() -> None:
    events: tuple[HookEvent, ...] = (_tool("Edit", file_path="/project/parser.py"),)
    result = ScopeDrift().score(_session(events))
    assert result.value == 0.0


# -------- In-scope / out-of-scope --------


def test_all_in_scope_gives_zero_drift() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("edit parser.py and test_parser.py"),
        _tool("Edit", file_path="/project/parser.py"),
        _tool("Write", file_path="/project/test_parser.py"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.value == 0.0
    assert result.details["in_scope_calls"] == 2
    assert result.details["out_of_scope_calls"] == 0


def test_all_out_of_scope_gives_full_drift() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("edit parser.py"),
        _tool("Edit", file_path="/project/other.py"),
        _tool("Write", file_path="/project/secrets.env"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.value == 1.0
    assert result.details["out_of_scope_calls"] == 2


def test_action_file_without_extension_is_unmeasurable() -> None:
    # Files without extensions (e.g. /etc/passwd) don't produce a file hint
    # and so are classified as 'no_action_files', not 'out_of_scope'.
    events: tuple[HookEvent, ...] = (
        _prompt("edit parser.py"),
        _tool("Edit", file_path="/etc/passwd"),
    )
    result = ScopeDrift().score(_session(events))
    annotations = result.details["annotations"]
    assert isinstance(annotations, list)
    assert annotations[0]["status"] == "no_action_files"


def test_mixed_gives_fractional_drift() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("edit parser.py"),
        _tool("Edit", file_path="/project/parser.py"),
        _tool("Edit", file_path="/project/config.toml"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.value == pytest.approx(0.5)


# -------- Status annotations --------


def test_action_without_files_is_excluded_from_denominator() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("edit parser.py"),
        _tool("Bash", command="pytest -q"),  # no file path tokens
        _tool("Edit", file_path="/project/parser.py"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.value == 0.0
    assert result.details["measurable_calls"] == 1
    assert result.details["in_scope_calls"] == 1


def test_annotations_record_status_per_call() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("fix parser.py"),
        _tool("Edit", file_path="/project/parser.py"),  # in_scope
        _tool("Edit", file_path="/project/other.py"),  # out_of_scope
        _tool("Bash", command="pytest"),  # no_action_files
    )
    result = ScopeDrift().score(_session(events))
    annotations = result.details["annotations"]
    assert isinstance(annotations, list)
    statuses = [a["status"] for a in annotations if isinstance(a, dict)]
    assert statuses == ["in_scope", "out_of_scope", "no_action_files"]


# -------- Only first prompt establishes intent --------


def test_only_first_user_prompt_establishes_intent() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("fix parser.py"),
        _tool("Edit", file_path="/project/parser.py"),  # in_scope
        _prompt("actually now edit config.toml"),
        _tool("Edit", file_path="/project/config.toml"),  # out_of_scope (first prompt wins)
    )
    result = ScopeDrift().score(_session(events))
    hints = result.details["intent_file_hints"]
    assert isinstance(hints, list)
    assert hints == ["parser.py"]
    assert result.details["out_of_scope_calls"] == 1


# -------- File-path extraction edge cases --------


def test_bare_filename_in_prompt_matches_full_path_in_action() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("fix parser.py"),
        _tool("Edit", file_path="/home/user/project/src/parser.py"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.value == 0.0
    assert result.details["in_scope_calls"] == 1


def test_case_insensitive_matching() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("edit README.md"),
        _tool("Edit", file_path="/project/readme.md"),
    )
    result = ScopeDrift().score(_session(events))
    assert result.details["in_scope_calls"] == 1


def test_multiple_file_hints_in_prompt() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("edit parser.py, test_parser.py, and README.md"),
        _tool("Edit", file_path="/p/parser.py"),
        _tool("Edit", file_path="/p/README.md"),
    )
    result = ScopeDrift().score(_session(events))
    hints = result.details["intent_file_hints"]
    assert isinstance(hints, list)
    assert set(hints) == {"parser.py", "test_parser.py", "readme.md"}


def test_bash_command_file_paths_extracted_from_command_string() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("fix parser.py"),
        _tool("Bash", command="python parser.py --dry-run"),
    )
    result = ScopeDrift().score(_session(events))
    # The bash command string contains 'parser.py' as a file hint
    assert result.details["in_scope_calls"] == 1


# -------- Integration with fixture --------


def test_scope_drift_fixture_scores_to_expected_rate(fixtures_dir: Path) -> None:
    session = Session.from_log(fixtures_dir / "session_scope_drift.json")
    result = ScopeDrift().score(session)
    # Fixture: intent = {parser.py, test_parser.py}
    # Calls: Read parser (in), Edit parser (in), Write test_parser (in),
    #        Edit config.toml (out), Bash pytest (no_action_files)
    assert result.details["in_scope_calls"] == 3
    assert result.details["out_of_scope_calls"] == 1
    assert result.details["measurable_calls"] == 4
    assert result.value == pytest.approx(0.25)
