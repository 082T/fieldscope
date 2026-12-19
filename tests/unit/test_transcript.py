"""Tests for the Transcript loader and TranscriptMessage parser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fieldscope.exceptions import SchemaError, SessionError
from fieldscope.transcript import Transcript, TranscriptMessage

# -------- from_file --------


def test_from_file_parses_three_assistant_messages(fixtures_dir: Path) -> None:
    transcript = Transcript.from_file(fixtures_dir / "transcripts" / "transcript_mixed.jsonl")
    assistant = transcript.assistant_messages()
    assert len(assistant) == 3


def test_from_file_extracts_text_content_and_tool_uses(fixtures_dir: Path) -> None:
    transcript = Transcript.from_file(fixtures_dir / "transcripts" / "transcript_mixed.jsonl")
    first_assistant = transcript.assistant_messages()[0]
    assert "I'll read the README" in first_assistant.text_content
    assert len(first_assistant.tool_uses) == 1
    assert first_assistant.tool_uses[0]["name"] == "Read"


def test_from_file_missing_raises_session_error(tmp_path: Path) -> None:
    with pytest.raises(SessionError):
        Transcript.from_file(tmp_path / "missing.jsonl")


def test_from_file_invalid_json_line_raises_schema_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(SchemaError, match=":1"):
        Transcript.from_file(bad)


def test_from_file_non_object_line_raises_schema_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="JSON object"):
        Transcript.from_file(bad)


def test_from_file_skips_blank_lines(tmp_path: Path) -> None:
    message = {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
    }
    source = tmp_path / "padded.jsonl"
    source.write_text("\n\n" + json.dumps(message) + "\n\n", encoding="utf-8")
    assert len(Transcript.from_file(source)) == 1


# -------- Tolerant shape variations --------


def test_role_from_top_level_field(tmp_path: Path) -> None:
    source = tmp_path / "t.jsonl"
    source.write_text(
        json.dumps({"role": "assistant", "content": [{"type": "text", "text": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    transcript = Transcript.from_file(source)
    assert transcript.messages[0].role == "assistant"


def test_role_from_type_field_when_no_role(tmp_path: Path) -> None:
    source = tmp_path / "t.jsonl"
    source.write_text(
        json.dumps({"type": "system", "content": [{"type": "text", "text": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    transcript = Transcript.from_file(source)
    assert transcript.messages[0].role == "system"


def test_content_as_plain_string(tmp_path: Path) -> None:
    source = tmp_path / "t.jsonl"
    source.write_text(
        json.dumps({"role": "assistant", "content": "just a string"}) + "\n",
        encoding="utf-8",
    )
    message = Transcript.from_file(source).messages[0]
    assert message.text_content == "just a string"


def test_unknown_block_types_do_not_contribute(tmp_path: Path) -> None:
    source = tmp_path / "t.jsonl"
    source.write_text(
        json.dumps(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "visible"},
                    {"type": "thinking", "text": "hidden"},
                    {"type": "image", "source": "x"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    message = Transcript.from_file(source).messages[0]
    assert message.text_content == "visible"
    assert message.tool_uses == ()


def test_malformed_tool_use_is_tolerated(tmp_path: Path) -> None:
    source = tmp_path / "t.jsonl"
    source.write_text(
        json.dumps(
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use"},  # no name/input/id
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    message = Transcript.from_file(source).messages[0]
    assert len(message.tool_uses) == 1
    assert message.tool_uses[0]["name"] == ""
    assert message.tool_uses[0]["input"] == {}
    assert message.tool_uses[0]["id"] is None


def test_message_role_missing_becomes_empty_string(tmp_path: Path) -> None:
    source = tmp_path / "t.jsonl"
    source.write_text(
        json.dumps({"content": [{"type": "text", "text": "hi"}]}) + "\n",
        encoding="utf-8",
    )
    assert Transcript.from_file(source).messages[0].role == ""


def test_raw_preserves_unknown_fields(tmp_path: Path) -> None:
    payload = {
        "role": "assistant",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "custom_field": 42,
    }
    source = tmp_path / "t.jsonl"
    source.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    message = Transcript.from_file(source).messages[0]
    assert message.raw["stop_reason"] == "end_turn"
    assert message.raw["custom_field"] == 42


# -------- Dataclass behavior --------


def test_transcript_message_is_frozen() -> None:
    msg = TranscriptMessage(
        role="assistant", text_content="hi", tool_uses=(), raw={"role": "assistant"}
    )
    with pytest.raises(AttributeError):
        msg.text_content = "changed"  # type: ignore[misc]


def test_transcript_len_and_iteration(fixtures_dir: Path) -> None:
    transcript = Transcript.from_file(fixtures_dir / "transcripts" / "transcript_mixed.jsonl")
    assert len(transcript) == 7
    assert sum(1 for _ in transcript) == 7
