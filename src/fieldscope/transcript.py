"""Tolerant loader for Claude Code assistant-message transcripts.

Claude Code writes its conversation transcripts as JSON-lines files at
``transcript_path``. The exact schema is not part of a public contract
and has shifted across CC releases, so :mod:`fieldscope`'s loader is
intentionally **tolerant**: it extracts the subset of information we
need (text content and tool-use blocks on assistant messages) and
preserves the raw payload so callers can inspect anything we didn't
model.

What we model
-------------
Each message exposes:

- ``role`` — ``"user"`` / ``"assistant"`` / ``"system"`` / other.
- ``text_content`` — concatenation of every ``{"type": "text"}`` block
  on the message, joined by newlines. Empty when the message carried
  no prose (e.g. a bare tool-use-only assistant turn).
- ``tool_uses`` — a tuple of ``{"name": str, "input": dict, "id": str | None}``
  dicts, one per tool-use block.
- ``raw`` — the original message dict, verbatim.

What we deliberately don't model
---------------------------------
- Images, thinking blocks, cache-control markers, citations: these
  survive in ``raw`` but don't contribute to ``text_content`` or
  ``tool_uses``.
- Tool *results* on user turns: used by future metrics, but the
  current :class:`SilentAssumption` metric does not need them.
- Nested content transforms: a tool-use block's ``input`` dict is
  passed through unchanged; no schema enforcement.

Any malformed line raises :class:`SchemaError` (annotated with the
line number); unreadable files raise :class:`SessionError`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from fieldscope.exceptions import SchemaError, SessionError


@dataclass(frozen=True, slots=True, kw_only=True)
class TranscriptMessage:
    """One message from a Claude Code transcript.

    Parameters
    ----------
    role : str
        The message role (``"user"`` / ``"assistant"`` / ``"system"`` /
        other). An empty string when CC's payload omitted it.
    text_content : str
        Concatenated text from all ``{"type": "text"}`` blocks.
    tool_uses : tuple[dict[str, object], ...]
        Parsed tool-use blocks. Each dict has ``name`` (str),
        ``input`` (dict), and ``id`` (str or None) keys.
    raw : dict[str, object]
        The original JSON payload for the message, preserved for
        callers that need fields the loader does not model.
    """

    role: str
    text_content: str
    tool_uses: tuple[dict[str, object], ...]
    raw: dict[str, object]


@dataclass(frozen=True, slots=True, kw_only=True)
class Transcript:
    """Ordered sequence of transcript messages.

    Parameters
    ----------
    messages : tuple[TranscriptMessage, ...]
        Messages in the order they appear in the transcript file.
    source_path : str
        Filesystem path the transcript was loaded from (or ``""``
        when constructed in-memory).
    """

    messages: tuple[TranscriptMessage, ...]
    source_path: str = field(default="")

    def __len__(self) -> int:
        """Return the number of messages in the transcript."""
        return len(self.messages)

    def __iter__(self) -> Iterator[TranscriptMessage]:
        """Iterate over messages in file order."""
        return iter(self.messages)

    def assistant_messages(self) -> tuple[TranscriptMessage, ...]:
        """Return only messages whose ``role`` is ``"assistant"``."""
        return tuple(m for m in self.messages if m.role == "assistant")

    @classmethod
    def from_file(cls, path: str | Path) -> Transcript:
        """Load a transcript from a JSONL file at ``path``.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the transcript JSONL file (typically what
            ``HookEvent.transcript_path`` points at).

        Returns
        -------
        Transcript
            Parsed transcript.

        Raises
        ------
        SessionError
            If the file cannot be read.
        SchemaError
            If any line is not valid JSON or the top-level value is
            not an object.
        """
        target = Path(path)
        try:
            text = target.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"Failed to read transcript from {target}: {exc}.") from exc
        messages: list[TranscriptMessage] = []
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{target}:{lineno} is not valid JSON: {exc.msg}.") from exc
            if not isinstance(payload, dict):
                raise SchemaError(
                    f"{target}:{lineno} must contain a JSON object, got {type(payload).__name__}."
                )
            messages.append(_parse_message(payload))
        return cls(messages=tuple(messages), source_path=str(target))


def _parse_message(payload: dict[str, object]) -> TranscriptMessage:
    """Build a :class:`TranscriptMessage` from a raw JSON object.

    Tolerant of missing fields and shape variations; the goal is to
    extract what we can without rejecting payloads whose edges don't
    match our expectations.
    """
    role = _extract_role(payload)
    content = _extract_content(payload)
    text_parts: list[str] = []
    tool_uses: list[dict[str, object]] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text_value = block.get("text")
            if isinstance(text_value, str):
                text_parts.append(text_value)
        elif block_type == "tool_use":
            tool_uses.append(_parse_tool_use(block))
    return TranscriptMessage(
        role=role,
        text_content="\n".join(text_parts),
        tool_uses=tuple(tool_uses),
        raw=dict(payload),
    )


def _extract_role(payload: dict[str, object]) -> str:
    direct = payload.get("role")
    if isinstance(direct, str):
        return direct
    message = payload.get("message")
    if isinstance(message, Mapping):
        role = message.get("role")
        if isinstance(role, str):
            return role
    type_field = payload.get("type")
    if isinstance(type_field, str):
        return type_field
    return ""


def _extract_content(payload: dict[str, object]) -> Sequence[object]:
    direct = payload.get("content")
    if isinstance(direct, list):
        return direct
    if isinstance(direct, str):
        return [{"type": "text", "text": direct}]
    message = payload.get("message")
    if isinstance(message, Mapping):
        nested = message.get("content")
        if isinstance(nested, list):
            return nested
        if isinstance(nested, str):
            return [{"type": "text", "text": nested}]
    return []


def _parse_tool_use(block: Mapping[str, object]) -> dict[str, object]:
    name = block.get("name", "")
    tool_input = block.get("input", {})
    tool_id = block.get("id")
    normalized_name: str = name if isinstance(name, str) else ""
    normalized_input: dict[str, object] = (
        dict(tool_input) if isinstance(tool_input, Mapping) else {}
    )
    normalized_id: str | None = tool_id if isinstance(tool_id, str) else None
    return {
        "name": normalized_name,
        "input": normalized_input,
        "id": normalized_id,
    }


__all__ = ["Transcript", "TranscriptMessage"]
