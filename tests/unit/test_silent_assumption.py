"""Tests for the SilentAssumption metric."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fieldscope import Session
from fieldscope.events import HookEvent, UserPromptSubmitEvent
from fieldscope.exceptions import SessionError
from fieldscope.metrics import SilentAssumption
from fieldscope.transcript import Transcript, TranscriptMessage

TS = datetime(2026, 12, 19, 19, 0, tzinfo=UTC)


def _make_session(transcript_path: str | None) -> Session:
    event = UserPromptSubmitEvent(
        session_id="s-sa",
        cwd="/tmp",
        timestamp=TS,
        prompt="hi",
        transcript_path=transcript_path,
    )
    return Session(session_id="s-sa", events=(event,))


def _transcript(messages: tuple[TranscriptMessage, ...]) -> Transcript:
    return Transcript(messages=messages, source_path="in-memory")


def _assistant(text: str, tool_uses: tuple[dict[str, object], ...]) -> TranscriptMessage:
    return TranscriptMessage(role="assistant", text_content=text, tool_uses=tool_uses, raw={})


def _tool_use(name: str) -> dict[str, object]:
    return {"name": name, "input": {}, "id": None}


# -------- Metric contract --------


def test_metric_id_is_stable() -> None:
    assert SilentAssumption.metric_id == "silent_assumption"


def test_default_construction_succeeds() -> None:
    metric = SilentAssumption()
    assert metric.min_text_chars == 20


def test_negative_threshold_rejected() -> None:
    with pytest.raises(ValueError, match="min_text_chars"):
        SilentAssumption(min_text_chars=-1)


# -------- Degradation paths (no / bad transcript) --------


def test_no_transcript_path_degrades_gracefully() -> None:
    result = SilentAssumption().score(_make_session(transcript_path=None))
    assert result.value == 0.0
    assert result.details["status"] == "no_transcript"


def test_unreadable_transcript_degrades_gracefully(tmp_path: Path) -> None:
    result = SilentAssumption().score(
        _make_session(transcript_path=str(tmp_path / "missing.jsonl"))
    )
    assert result.value == 0.0
    assert result.details["status"] == "transcript_unreadable"


def test_multiple_transcript_paths_degrade() -> None:
    events: tuple[HookEvent, ...] = (
        UserPromptSubmitEvent(
            session_id="s1", cwd="/tmp", timestamp=TS, prompt="a", transcript_path="/a"
        ),
        UserPromptSubmitEvent(
            session_id="s1", cwd="/tmp", timestamp=TS, prompt="b", transcript_path="/b"
        ),
    )
    result = SilentAssumption().score(Session(session_id="s1", events=events))
    assert result.value == 0.0
    assert result.details["status"] == "multiple_transcripts"


# -------- Scoring with injected transcripts --------


def test_scoring_against_mixed_fixture(fixtures_dir: Path, tmp_path: Path) -> None:
    # Render the session fixture so the transcript_path points at the fixture file
    template = (fixtures_dir / "session_with_transcript.json").read_text(encoding="utf-8")
    transcript_src = fixtures_dir / "transcripts" / "transcript_mixed.jsonl"
    session_file = tmp_path / "session.json"
    session_file.write_text(
        template.replace("TRANSCRIPT_PATH_PLACEHOLDER", str(transcript_src).replace("\\", "\\\\")),
        encoding="utf-8",
    )
    session = Session.from_log(session_file)
    result = SilentAssumption().score(session)
    assert result.details["status"] == "ok"
    # Fixture has 3 assistant messages with tool uses; the Edit-only message is silent.
    assert result.details["assistant_messages_with_tools"] == 3
    assert result.details["silent_messages"] == 1
    assert result.value == pytest.approx(1 / 3)


def test_message_with_long_narration_is_not_silent() -> None:
    transcript = _transcript(
        (_assistant("I will now read the README to understand the project.", (_tool_use("Read"),)),)
    )
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    assert result.value == 0.0
    assert result.details["silent_messages"] == 0


def test_bare_tool_use_message_is_silent() -> None:
    transcript = _transcript((_assistant("", (_tool_use("Edit"),)),))
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    assert result.value == 1.0
    assert result.details["silent_messages"] == 1


def test_messages_without_tool_uses_do_not_contribute() -> None:
    transcript = _transcript(
        (
            _assistant("Here is my thinking about the task...", ()),
            _assistant("", (_tool_use("Bash"),)),
        )
    )
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    # Only one message had tool uses; it was silent → 1.0
    assert result.details["assistant_messages_with_tools"] == 1
    assert result.value == 1.0


def test_declaration_rate_counted_when_tool_name_appears_in_text() -> None:
    transcript = _transcript(
        (
            _assistant(
                "I will use Read to open the file and then Bash to run the tests.",
                (_tool_use("Read"), _tool_use("Bash")),
            ),
        )
    )
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    assert result.details["total_tool_invocations"] == 2
    assert result.details["total_distinct_tools"] == 2
    assert result.details["declared_distinct_tools"] == 2
    assert result.details["declaration_rate"] == 1.0


def test_tool_use_without_mention_not_counted_as_declared() -> None:
    transcript = _transcript(
        (_assistant("Let me take a look.", (_tool_use("Read"), _tool_use("Edit"))),)
    )
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    assert result.details["declared_distinct_tools"] == 0


def test_declaration_rate_deduplicates_within_a_message() -> None:
    # Three Edit uses with a single "edit" mention in text must count
    # as 1 declared / 1 distinct tool, not 3/3 — declaration_rate's
    # numerator and denominator are per-message distinct tool names.
    transcript = _transcript(
        (
            _assistant(
                "I'll edit the file to fix the bug.",
                (_tool_use("Edit"), _tool_use("Edit"), _tool_use("Edit")),
            ),
        )
    )
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    assert result.details["total_tool_invocations"] == 3  # raw invocation count preserved
    assert result.details["total_distinct_tools"] == 1
    assert result.details["declared_distinct_tools"] == 1
    assert result.details["declaration_rate"] == 1.0


def test_mixed_silent_and_narrated_messages_fractional_rate() -> None:
    transcript = _transcript(
        (
            _assistant(
                "I will read the project README now, please stand by.", (_tool_use("Read"),)
            ),
            _assistant("", (_tool_use("Edit"),)),
            _assistant("Done with the edit, the file is now corrected.", (_tool_use("Write"),)),
        )
    )
    metric = SilentAssumption(transcript_loader=lambda _path: transcript)
    result = metric.score(_make_session(transcript_path="/synthetic"))
    assert result.details["assistant_messages_with_tools"] == 3
    assert result.details["silent_messages"] == 1
    assert result.value == pytest.approx(1 / 3)


def test_custom_threshold_changes_what_counts_as_silent() -> None:
    transcript = _transcript((_assistant("ok.", (_tool_use("Read"),)),))
    default = SilentAssumption(transcript_loader=lambda _path: transcript)
    assert default.score(_make_session(transcript_path="/synthetic")).value == 1.0
    loose = SilentAssumption(min_text_chars=2, transcript_loader=lambda _path: transcript)
    assert loose.score(_make_session(transcript_path="/synthetic")).value == 0.0


def test_injected_loader_can_raise_fieldscope_error() -> None:
    def failing_loader(_path: str) -> Transcript:
        raise SessionError("boom")

    metric = SilentAssumption(transcript_loader=failing_loader)
    result = metric.score(_make_session(transcript_path="/anything"))
    assert result.value == 0.0
    assert result.details["status"] == "transcript_unreadable"


# -------- Threat-model: don't echo attacker-controlled paths --------


def test_degraded_details_carry_same_shape_as_ok_details() -> None:
    # Downstream consumers code against the ok payload's key set.
    # Degraded payloads must expose the same keys (possibly with
    # empty/zero values) so callers can read details["transcript_source"]
    # without branching on status.
    ok_transcript = Transcript(
        messages=(_assistant("", (_tool_use("Edit"),)),),
        source_path="in-memory",
    )
    ok_result = SilentAssumption(transcript_loader=lambda _p: ok_transcript).score(
        _make_session(transcript_path="/synthetic")
    )
    no_transcript_result = SilentAssumption().score(_make_session(transcript_path=None))
    # Every key in the ok payload must appear in the degraded payload.
    missing = set(ok_result.details) - set(no_transcript_result.details)
    assert missing == set(), f"degraded payload missing keys: {missing}"


def test_transcript_source_in_ok_result_is_basename_only() -> None:
    transcript = Transcript(
        messages=(_assistant("", (_tool_use("Edit"),)),),
        source_path="/home/user/.claude/projects/foo/abc-123.jsonl",
    )
    metric = SilentAssumption(transcript_loader=lambda _p: transcript)
    result = metric.score(_make_session(transcript_path="/etc/passwd"))
    assert result.details["transcript_source"] == "abc-123.jsonl"
    # Specifically, nothing from the resolved absolute path leaks.
    for key, value in result.details.items():
        if isinstance(value, str):
            assert "/home/user" not in value, f"{key!r} leaked the resolved path"


def test_transcript_unreadable_reason_does_not_echo_attacker_path() -> None:
    # A hostile session JSON could put /etc/shadow (or any
    # information-bearing string) in transcript_path. We publish the
    # **basename** (enough to debug benign misconfiguration) but must
    # not echo the resolved prefix or the exception's message
    # content into details["reason"] that may end up in shared
    # reports.
    hostile_path = "/etc/some-sensitive-directory/abc-123.jsonl"
    sensitive_exception_body = "SMUGGLED-SECRET-AWSKEYSTRING"

    def failing_loader(_path: str) -> Transcript:
        raise SessionError(sensitive_exception_body)

    metric = SilentAssumption(transcript_loader=failing_loader)
    result = metric.score(_make_session(transcript_path=hostile_path))
    reason = result.details["reason"]
    assert isinstance(reason, str)
    # Resolved directory prefix must not appear.
    assert "/etc/" not in reason
    assert "some-sensitive-directory" not in reason
    # Exception message body must not appear.
    assert sensitive_exception_body not in reason
    # The exception *type* and basename are allowed (debug utility).
    assert "SessionError" in reason
    assert "abc-123.jsonl" in reason
