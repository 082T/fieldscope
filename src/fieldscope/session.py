"""Normalized container for a single Claude Code trajectory.

A :class:`Session` is the fundamental object :mod:`fieldscope` operates
on. It holds the ordered sequence of hook events produced by one Claude
Code session, plus the metadata needed to round-trip the session to
disk and back without losing information.

The on-disk format is JSON with a ``schema_version`` key at the root so
older :mod:`fieldscope` releases can refuse to load files written by
newer ones (rather than silently dropping unknown fields).

Examples
--------
>>> from fieldscope import Session
>>> # session = Session.from_log("transcripts/2026-12-19-session.json")
>>> # session.save("reports/2026-12-19-session.json")
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from fieldscope._io import atomic_write_text
from fieldscope.events import HookEvent, parse_event
from fieldscope.exceptions import SchemaError, SessionError, SessionVersionError

_PATH_HINT: str = (
    "Pass either a str path or a pathlib.Path pointing at a fieldscope session JSON file."
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Session:
    """A single Claude Code trajectory, normalized for metric scoring.

    Parameters
    ----------
    session_id : str
        Claude Code's own session identifier. Every :class:`HookEvent`
        in :attr:`events` must share this value; otherwise :mod:`fieldscope`
        has been handed a mixed-session log, which is a schema error.
    events : tuple[HookEvent, ...]
        Ordered sequence of hook events. Ordering is preserved as given
        (:mod:`fieldscope` does not re-sort by timestamp — some parallel
        tool calls legitimately emit non-monotonic timestamps).
    schema_version : int, optional
        On-disk schema version; defaults to the current
        :attr:`Session.SCHEMA_VERSION`. Sessions loaded from newer
        schema versions raise :class:`SessionVersionError`.

    Raises
    ------
    SchemaError
        If any event's ``session_id`` differs from the session's.
    SessionVersionError
        If ``schema_version`` exceeds :attr:`Session.SCHEMA_VERSION`
        (session was written by a newer :mod:`fieldscope`).

    Examples
    --------
    >>> from datetime import datetime, timezone
    >>> from fieldscope.events import UserPromptSubmitEvent
    >>> event = UserPromptSubmitEvent(
    ...     session_id="s1",
    ...     cwd="/tmp",
    ...     timestamp=datetime(2026, 12, 19, 19, 0, tzinfo=timezone.utc),
    ...     prompt="hi",
    ... )
    >>> session = Session(session_id="s1", events=(event,))
    >>> len(session)
    1
    """

    SCHEMA_VERSION: ClassVar[int] = 1

    session_id: str
    events: tuple[HookEvent, ...]
    schema_version: int = field(default=SCHEMA_VERSION)

    def __post_init__(self) -> None:
        """Validate cross-event invariants that ``__init__`` cannot enforce."""
        if self.schema_version > type(self).SCHEMA_VERSION:
            raise SessionVersionError(
                f"Session was written with schema_version={self.schema_version}, "
                f"but this fieldscope release only supports up to "
                f"schema_version={type(self).SCHEMA_VERSION}. Upgrade fieldscope "
                f"or re-export the session with an older writer."
            )
        _validate_session_id(self.session_id)
        for index, event in enumerate(self.events):
            if event.session_id != self.session_id:
                raise SchemaError(
                    f"Session has session_id={self.session_id!r} but event[{index}] "
                    f"(a {type(event).__name__}) carries session_id={event.session_id!r}. "
                    f"Sessions must not mix events from different Claude Code runs."
                )

    def __len__(self) -> int:
        """Return the number of hook events in the session."""
        return len(self.events)

    def __iter__(self) -> Iterator[HookEvent]:
        """Iterate over hook events in on-disk order."""
        return iter(self.events)

    def to_dict(self) -> dict[str, object]:
        """Serialize this session to a JSON-ready dict.

        Returns
        -------
        dict[str, object]
            Mapping with ``schema_version``, ``session_id``, and ``events``
            (a list of per-event dicts).
        """
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "events": [event.to_dict() for event in self.events],
        }

    def save(self, path: str | Path) -> None:
        """Write this session to ``path`` as JSON, atomically.

        The destination is written via a temp-then-replace swap so a
        crash mid-save cannot corrupt an existing file at ``path``.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file. The parent directory must already exist.

        Raises
        ------
        SessionError
            If the destination cannot be written.
        """
        target = _coerce_path(path)
        try:
            payload = json.dumps(self.to_dict(), indent=2, sort_keys=False)
            atomic_write_text(target, payload + "\n")
        except OSError as exc:
            raise SessionError(
                f"Failed to write session to {target}: {exc}. "
                f"Check that the parent directory exists and is writable."
            ) from exc

    def to_jsonl(self, path: str | Path) -> None:
        """Write this session as a JSON-lines file, atomically.

        JSONL is the on-disk shape the live ``fieldscope hook capture``
        command produces: one event per line, no top-level wrapper.
        The ``session_id`` is implicit in the events themselves; empty
        sessions write an empty file.

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file. The parent directory must already exist.

        Raises
        ------
        SessionError
            If the destination cannot be written.
        """
        target = _coerce_path(path)
        lines = [json.dumps(event.to_dict(), separators=(",", ":")) for event in self.events]
        payload = ("\n".join(lines) + "\n") if lines else ""
        try:
            atomic_write_text(target, payload)
        except OSError as exc:
            raise SessionError(f"Failed to write session JSONL to {target}: {exc}.") from exc

    @classmethod
    def load(cls, path: str | Path) -> Session:
        """Load a session from ``path``, dispatching on the file suffix.

        Delegates to :meth:`Session.from_jsonl` when ``path`` ends in
        ``.jsonl`` (case-insensitive) and to :meth:`Session.from_log`
        for every other suffix (including ``.json``). Useful when a
        caller holds a path whose format is not known at the call site.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to a session file produced by :meth:`save` or
            :meth:`to_jsonl`.

        Returns
        -------
        Session
            Reconstructed session.

        Raises
        ------
        SessionError
            If the file cannot be read.
        SchemaError
            If the file contents violate the expected schema.
        """
        target = _coerce_path(path)
        if target.suffix.lower() == ".jsonl":
            return cls.from_jsonl(target)
        return cls.from_log(target)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> Session:
        """Load a session from a JSON-lines file.

        Each non-empty line is parsed as a single hook event. Blank
        lines are ignored. All events in the file must share a single
        ``session_id``; mixed-session files raise :class:`SchemaError`.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to the JSONL file.

        Returns
        -------
        Session
            Reconstructed session.

        Raises
        ------
        SessionError
            If the file cannot be read or contains no events.
        SchemaError
            If any line is malformed or events disagree on ``session_id``.
        """
        target = _coerce_path(path)
        try:
            text = target.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(f"Failed to read session JSONL from {target}: {exc}.") from exc
        events: list[HookEvent] = []
        session_ids: set[str] = set()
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
            try:
                event = parse_event(payload)
            except SchemaError as exc:
                raise SchemaError(f"{target}:{lineno}: {exc}") from exc
            events.append(event)
            session_ids.add(event.session_id)
        if not session_ids:
            raise SessionError(f"JSONL file {target} contains no events; cannot infer session_id.")
        if len(session_ids) > 1:
            raise SchemaError(
                f"JSONL file {target} mixes multiple session_ids: "
                f"{sorted(session_ids)}. Each file must contain events from a "
                f"single session."
            )
        session_id = session_ids.pop()
        return cls(session_id=session_id, events=tuple(events))

    @classmethod
    def from_log(cls, path: str | Path) -> Session:
        """Load a session from a JSON log on disk.

        Parameters
        ----------
        path : str or pathlib.Path
            Path to a JSON file previously written by :meth:`save`, or
            to any file matching the documented on-disk schema.

        Returns
        -------
        Session
            A new :class:`Session` with event ordering preserved.

        Raises
        ------
        SessionError
            If the file cannot be read.
        SchemaError
            If the file's contents violate the expected schema (missing
            keys, wrong types, unknown event discriminators).
        SessionVersionError
            If ``schema_version`` exceeds :attr:`SCHEMA_VERSION`.
        """
        target = _coerce_path(path)
        try:
            text = target.read_text(encoding="utf-8")
        except OSError as exc:
            raise SessionError(
                f"Failed to read session from {target}: {exc}. {_PATH_HINT}"
            ) from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SchemaError(
                f"File {target} is not valid JSON: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})."
            ) from exc
        if not isinstance(data, dict):
            raise SchemaError(
                f"Session file {target} must contain a JSON object at the top "
                f"level; got {type(data).__name__}."
            )
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Session:
        """Build a session from its dict representation.

        This is the inverse of :meth:`to_dict` and the shared code path
        for :meth:`from_log` and any future live-attachment loader.

        Parameters
        ----------
        data : Mapping[str, object]
            Mapping with ``schema_version``, ``session_id``, and ``events``
            keys. Unknown top-level keys are rejected.

        Returns
        -------
        Session
            The reconstructed session.

        Raises
        ------
        SchemaError
            On missing or malformed top-level fields.
        SessionVersionError
            On unreadable ``schema_version``.
        """
        schema_version = _require_int(data, "schema_version")
        session_id = _require_str(data, "session_id")
        raw_events = _require_sequence(data, "events")
        unknown = set(data) - {"schema_version", "session_id", "events"}
        if unknown:
            raise SchemaError(
                f"Unknown top-level fields in session payload: {sorted(unknown)}. "
                f"Expected keys: ['schema_version', 'session_id', 'events']."
            )
        events = tuple(_parse_event_payload(index, item) for index, item in enumerate(raw_events))
        return cls(
            schema_version=schema_version,
            session_id=session_id,
            events=events,
        )


def _parse_event_payload(index: int, item: object) -> HookEvent:
    """Parse one entry from the ``events`` list, decorating errors with the index."""
    if not isinstance(item, Mapping):
        raise SchemaError(f"events[{index}] must be a JSON object, got {type(item).__name__}.")
    try:
        return parse_event(item)
    except SchemaError as exc:
        raise SchemaError(f"events[{index}]: {exc}") from exc


def _coerce_path(path: str | Path) -> Path:
    if isinstance(path, Path):
        return path
    return Path(path)


def _require_int(data: Mapping[str, object], key: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise SchemaError(f"Field {key!r} must be an int, got {type(value).__name__}.")
    return value


def _require_str(data: Mapping[str, object], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        raise SchemaError(f"Field {key!r} must be a str, got {type(value).__name__}.")
    return value


def _require_sequence(data: Mapping[str, object], key: str) -> Sequence[object]:
    value = data.get(key)
    if not isinstance(value, list):
        raise SchemaError(f"Field {key!r} must be a list, got {type(value).__name__}.")
    return value


def _validate_session_id(session_id: str) -> None:
    """Reject session IDs that would be unsafe as a filename stem.

    ``session_id`` is used as the stem of the per-session JSONL file
    under ``~/.fieldscope/sessions/``, so empty, whitespace-only, or
    path-separator-bearing values would either collide or escape the
    intended directory. Reject at construction time rather than at
    write time so the problem surfaces where it originates.
    """
    if not session_id or not session_id.strip():
        raise SchemaError("Session.session_id must be a non-empty, non-whitespace string.")
    forbidden = {"/", "\\", "\0"}
    bad = forbidden & set(session_id)
    if bad:
        raise SchemaError(
            f"Session.session_id {session_id!r} contains forbidden character(s) "
            f"{sorted(bad)!r}; path separators and nulls would escape the "
            f"per-session file layout."
        )
    if session_id in {".", ".."}:
        raise SchemaError(f"Session.session_id {session_id!r} is a reserved directory name.")


__all__ = ["Session"]
