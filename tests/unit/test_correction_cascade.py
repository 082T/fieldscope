"""Tests for the CorrectionCascade metric."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fieldscope import Session
from fieldscope.events import (
    HookEvent,
    PreToolUseEvent,
    StopEvent,
    UserPromptSubmitEvent,
)
from fieldscope.metrics import CorrectionCascade

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


def _prompt(text: str) -> UserPromptSubmitEvent:
    return UserPromptSubmitEvent(session_id="s1", cwd="/tmp", timestamp=TS, prompt=text)


def _tool_call(tool_name: str = "Read") -> PreToolUseEvent:
    return PreToolUseEvent(
        session_id="s1",
        cwd="/tmp",
        timestamp=TS,
        tool_name=tool_name,
        tool_input={"file_path": "/tmp/a"},
    )


def _stop() -> StopEvent:
    return StopEvent(session_id="s1", cwd="/tmp", timestamp=TS, stop_hook_active=False)


def _session(events: tuple[HookEvent, ...]) -> Session:
    return Session(session_id="s1", events=events)


# -------- Metric contract --------


def test_metric_id_is_stable() -> None:
    assert CorrectionCascade.metric_id == "correction_cascade"


def test_empty_session_returns_zero() -> None:
    result = CorrectionCascade().score(_session(()))
    assert result.value == 0.0
    assert result.details["user_turn_count"] == 0
    assert result.details["correction_count"] == 0


# -------- Initial prompts never count as corrections --------


def test_single_prompt_session_has_zero_rate() -> None:
    events: tuple[HookEvent, ...] = (_prompt("do a thing"),)
    result = CorrectionCascade().score(_session(events))
    assert result.value == 0.0
    assert result.details["user_turn_count"] == 1


def test_initial_prompt_with_correction_words_doesnt_count() -> None:
    events: tuple[HookEvent, ...] = (_prompt("no idea what this does, explain"),)
    result = CorrectionCascade().score(_session(events))
    assert result.details["correction_count"] == 0


# -------- Correction detection heuristics --------


@pytest.mark.parametrize(
    "followup_prompt",
    [
        "no, that's not what I wanted",
        "wait, use TSV not CSV",
        "stop, we should not have touched that file",
        "actually, let me rethink this",
        "don't delete the build directory",
        "revert that change please",
        "undo that",
        "that's wrong, try again",
        "that's not right",
        "I meant the other file",
        "you misunderstood my request",
        "rollback that migration",
    ],
)
def test_correction_patterns_match_common_phrasings(followup_prompt: str) -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("do a thing"),
        _prompt(followup_prompt),
    )
    result = CorrectionCascade().score(_session(events))
    assert result.details["correction_count"] == 1
    assert result.value == pytest.approx(1.0)


@pytest.mark.parametrize(
    "followup_prompt",
    [
        "now run the tests",
        "add a docstring to that function",
        "please commit your work",
        "thanks, continue with the next task",
        # Weak leading markers only count when followed by punctuation
        # and in short prompts — these should pass through:
        "no worries, continue with the task",
        "wait a moment while I think",
        "actually, let's start with reading the config files to understand the structure first",
        "stop by my office later",
        # Generic "don't + verb" matches must not trigger — the
        # pattern is restricted to concrete coding-agent verbs:
        "don't try to fix this until the CI passes",
        "don't use the GPU for this preprocessing",
        "don't call it that in the paper",
    ],
)
def test_non_correction_followups_do_not_count(followup_prompt: str) -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("do a thing"),
        _prompt(followup_prompt),
    )
    result = CorrectionCascade().score(_session(events))
    assert result.details["correction_count"] == 0
    assert result.value == 0.0


# -------- Depth --------


def test_depth_counts_tool_calls_in_corrected_turn() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("write a CSV parser"),
        _tool_call(),
        _tool_call(),
        _tool_call(),
        _stop(),
        _prompt("no, I meant TSV"),
    )
    result = CorrectionCascade().score(_session(events))
    corrections = result.details["corrections"]
    assert isinstance(corrections, list)
    assert len(corrections) == 1
    first = corrections[0]
    assert isinstance(first, dict)
    assert first["depth"] == 3


def test_depth_resets_between_turns() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("initial"),
        _tool_call(),
        _prompt("do more work"),  # non-correction followup
        _tool_call(),
        _tool_call(),
        _prompt("undo it"),  # correction with depth=2
    )
    result = CorrectionCascade().score(_session(events))
    assert result.details["correction_count"] == 1
    corrections = result.details["corrections"]
    assert isinstance(corrections, list)
    first = corrections[0]
    assert isinstance(first, dict)
    assert first["depth"] == 2


def test_zero_depth_correction_when_no_tool_calls_in_prior_turn() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("initial"),
        _prompt("no, wait"),  # no tool calls between; depth = 0
    )
    result = CorrectionCascade().score(_session(events))
    assert result.details["correction_count"] == 1
    assert result.details["mean_depth"] == 0.0
    assert result.details["max_depth"] == 0


def test_max_depth_tracks_the_deepest_correction() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("initial"),
        _tool_call(),
        _prompt("no, undo"),  # depth=1
        _tool_call(),
        _tool_call(),
        _tool_call(),
        _prompt("no, undo again"),  # depth=3
    )
    result = CorrectionCascade().score(_session(events))
    assert result.details["max_depth"] == 3
    assert result.details["correction_count"] == 2
    assert result.details["mean_depth"] == pytest.approx(2.0)


# -------- Correction rate denominator --------


def test_rate_is_corrections_over_followup_turns() -> None:
    events: tuple[HookEvent, ...] = (
        _prompt("initial"),
        _prompt("no, undo"),  # correction #1
        _prompt("add a test"),  # non-correction
        _prompt("don't commit that"),  # correction #2
    )
    result = CorrectionCascade().score(_session(events))
    # 2 corrections out of 3 followup turns = 2/3
    assert result.value == pytest.approx(2 / 3)
    assert result.details["user_turn_count"] == 4
    assert result.details["correction_count"] == 2


# -------- Integration with fixture --------


def test_correction_fixture_scores_to_expected_rate(fixtures_dir: Path) -> None:
    session = Session.from_log(fixtures_dir / "session_with_corrections.json")
    result = CorrectionCascade().score(session)
    # Fixture: 3 user turns, 2 corrections ("no, I meant TSV", "undo that rename")
    assert result.details["user_turn_count"] == 3
    assert result.details["correction_count"] == 2
    assert result.value == pytest.approx(1.0)


def test_correction_fixture_captures_depth(fixtures_dir: Path) -> None:
    session = Session.from_log(fixtures_dir / "session_with_corrections.json")
    result = CorrectionCascade().score(session)
    # First correction after 1 tool call (Write); second after 2 (Edit + mv)
    corrections = result.details["corrections"]
    assert isinstance(corrections, list)
    depths = [c["depth"] for c in corrections if isinstance(c, dict)]
    assert depths == [1, 2]


def test_metric_result_round_trips_via_report(fixtures_dir: Path, tmp_path: Path) -> None:
    from fieldscope import SessionReport

    session = Session.from_log(fixtures_dir / "session_with_corrections.json")
    report = SessionReport.compute(session, metrics=[CorrectionCascade()])
    destination = tmp_path / "report.json"
    report.save(destination)
    reloaded = SessionReport.from_log(destination)
    assert reloaded == report


# -------- short_prompt_threshold kwarg --------


def test_short_prompt_threshold_excludes_longer_pivots() -> None:
    # The weak leading marker ("actually,") normally counts when the
    # whole prompt is short. With a strict threshold of 20, an 80-char
    # prompt no longer qualifies.
    long_pivot = "actually, let's think about the design of the whole system before coding"
    events: tuple[HookEvent, ...] = (
        _prompt("start building"),
        _prompt(long_pivot),
    )
    default = CorrectionCascade().score(_session(events))
    strict = CorrectionCascade(short_prompt_threshold=20).score(_session(events))
    assert default.details["correction_count"] == 1
    assert strict.details["correction_count"] == 0
    # The configured threshold flows into details for audit.
    assert strict.details["short_prompt_threshold"] == 20


def test_short_prompt_threshold_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="short_prompt_threshold"):
        CorrectionCascade(short_prompt_threshold=-1)
