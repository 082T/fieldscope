"""Typed hook event dataclasses for Claude Code's nine lifecycle events.

Claude Code (as of the 1.0 series) emits one of nine ``hook_event_name``
values on every lifecycle callback. :mod:`fieldscope.events` provides a
frozen, slotted dataclass per event plus a :func:`parse_event` factory
that dispatches on the discriminator field.

The on-disk JSON shape is the shape Claude Code itself writes to hook
scripts, with one addition: a ``timestamp`` field (ISO 8601 UTC) that
:mod:`fieldscope` captures at hook-fire time. This is the only field the
library adds on top of Claude Code's native payload.

Design notes
------------
- Events are ``frozen=True`` so they're hashable, round-trip-safe, and
  cannot be accidentally mutated by metric scorers downstream.
- ``slots=True`` + ``kw_only=True`` gives per-event memory savings
  (sessions can run to thousands of events) and lets subclasses add
  required fields even when the base has optional ones.
- The ``HOOK_EVENT_NAME`` class attribute is the discriminator; the
  module-level ``_EVENT_TYPES`` table makes the mapping explicit rather
  than relying on ``__init_subclass__`` magic.
- Literal-typed fields (``trigger``, ``source``, ``reason``) are
  validated in ``__post_init__`` because Python does not enforce
  :class:`typing.Literal` at runtime.

See Also
--------
fieldscope.session.Session : container that holds a tuple of these events.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import ClassVar, Final, Literal, TypeAlias, get_args

from fieldscope.exceptions import SchemaError, SchemaWarning

HookEventName: TypeAlias = Literal[
    "PreToolUse",
    "PostToolUse",
    "UserPromptSubmit",
    "Notification",
    "Stop",
    "SubagentStop",
    "PreCompact",
    "SessionStart",
    "SessionEnd",
]
"""Discriminator values for every Claude Code hook event."""


PreCompactTrigger: TypeAlias = Literal["manual", "auto"]
SessionStartSource: TypeAlias = Literal["startup", "resume", "clear", "compact"]
SessionEndReason: TypeAlias = Literal["clear", "logout", "prompt_input_exit", "other"]


@dataclass(frozen=True, slots=True, kw_only=True)
class HookEvent:
    """Base class for every Claude Code hook event.

    Common fields are the ones Claude Code includes on every hook payload
    (``session_id``, ``transcript_path``, ``cwd``) plus the library-added
    ``timestamp``. Subclasses add event-specific fields on top.

    Parameters
    ----------
    session_id : str
        Opaque identifier shared by every event in a single Claude Code
        session. Matches CC's own ``session_id`` field.
    cwd : str
        Working directory the Claude Code session was launched from.
    timestamp : datetime
        Timezone-aware moment the hook fired. :mod:`fieldscope` captures
        this at hook-script invocation time; it is not emitted by Claude
        Code itself.
    transcript_path : str, optional
        Filesystem path to the Claude Code conversation transcript, when
        Claude Code's hook payload includes it.
    extras : dict[str, object], optional
        Any hook-payload fields :mod:`fieldscope` does not currently
        model. Populated by :func:`parse_event` in lenient mode (the
        default) so forward-compatible schema drift does not reject
        otherwise-valid events. Merged back into :meth:`to_dict` output
        so round-trips preserve the full payload.
    """

    HOOK_EVENT_NAME: ClassVar[str] = ""

    session_id: str
    cwd: str
    timestamp: datetime
    transcript_path: str | None = None
    extras: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize this event to a JSON-ready dict.

        The returned dict includes the ``hook_event_name`` discriminator
        as the first key so round-tripping through :func:`parse_event`
        preserves the subclass identity. Any ``extras`` are merged
        inline at the top level (not nested).

        Returns
        -------
        dict[str, object]
            Mapping with the discriminator plus every dataclass field
            (datetimes rendered as ISO 8601 strings) plus any ``extras``.
        """
        data: dict[str, object] = {"hook_event_name": type(self).HOOK_EVENT_NAME}
        for dc_field in fields(self):
            if dc_field.name == "extras":
                continue
            value = getattr(self, dc_field.name)
            data[dc_field.name] = value.isoformat() if isinstance(value, datetime) else value
        for extra_key, extra_value in self.extras.items():
            if extra_key not in data:
                data[extra_key] = extra_value
        return data


@dataclass(frozen=True, slots=True, kw_only=True)
class PreToolUseEvent(HookEvent):
    """Emitted immediately before Claude Code invokes a tool.

    Parameters
    ----------
    tool_name : str
        The tool Claude Code is about to call (``Read``, ``Edit``,
        ``Bash``, MCP tool name, etc.).
    tool_input : dict[str, object]
        The argument payload passed to the tool. Shape varies per tool.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["PreToolUse"]] = "PreToolUse"

    tool_name: str
    tool_input: dict[str, object]


@dataclass(frozen=True, slots=True, kw_only=True)
class PostToolUseEvent(HookEvent):
    """Emitted after a tool call returns (successfully or not).

    Parameters
    ----------
    tool_name : str
        The tool that was invoked. Matches the paired ``PreToolUseEvent``.
    tool_input : dict[str, object]
        The argument payload that was passed to the tool.
    tool_response : dict[str, object] or str, optional
        The tool's return value. Shape is tool-specific — string for
        Bash-style tools, dict for structured tools, ``None`` when the
        tool failed before producing output.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["PostToolUse"]] = "PostToolUse"

    tool_name: str
    tool_input: dict[str, object]
    tool_response: dict[str, object] | str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UserPromptSubmitEvent(HookEvent):
    """Emitted when the user submits a prompt to Claude Code.

    Parameters
    ----------
    prompt : str
        The exact text the user submitted.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["UserPromptSubmit"]] = "UserPromptSubmit"

    prompt: str


@dataclass(frozen=True, slots=True, kw_only=True)
class NotificationEvent(HookEvent):
    """Emitted when Claude Code surfaces a notification to the user.

    Parameters
    ----------
    message : str
        The notification message text.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["Notification"]] = "Notification"

    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class StopEvent(HookEvent):
    """Emitted when Claude Code finishes a top-level turn.

    Parameters
    ----------
    stop_hook_active : bool
        ``True`` if the ``Stop`` hook itself is currently being invoked,
        preventing infinite recursion. Claude Code sets this flag on the
        payload; scorers can usually ignore it.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["Stop"]] = "Stop"

    stop_hook_active: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class SubagentStopEvent(HookEvent):
    """Emitted when a subagent (Task tool invocation) finishes.

    Parameters
    ----------
    stop_hook_active : bool
        Same semantics as :class:`StopEvent.stop_hook_active`.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["SubagentStop"]] = "SubagentStop"

    stop_hook_active: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class PreCompactEvent(HookEvent):
    """Emitted immediately before Claude Code compacts the conversation.

    Parameters
    ----------
    trigger : Literal["manual", "auto"]
        Whether the user requested compaction (``"manual"``) or Claude
        Code reached its context budget (``"auto"``).
    custom_instructions : str, optional
        Compaction instructions passed via ``/compact`` (``None`` for
        auto-compact).
    """

    HOOK_EVENT_NAME: ClassVar[Literal["PreCompact"]] = "PreCompact"

    trigger: PreCompactTrigger
    custom_instructions: str | None = None

    def __post_init__(self) -> None:
        """Validate the ``trigger`` field against its ``Literal`` values."""
        _validate_literal("trigger", self.trigger, PreCompactTrigger)


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionStartEvent(HookEvent):
    """Emitted at the beginning of a Claude Code session.

    Parameters
    ----------
    source : Literal["startup", "resume", "clear", "compact"]
        How the session started: fresh launch, ``--resume``, ``/clear``,
        or post-compaction continuation.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["SessionStart"]] = "SessionStart"

    source: SessionStartSource

    def __post_init__(self) -> None:
        """Validate the ``source`` field against its ``Literal`` values."""
        _validate_literal("source", self.source, SessionStartSource)


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionEndEvent(HookEvent):
    """Emitted when a Claude Code session ends.

    Parameters
    ----------
    reason : Literal["clear", "logout", "prompt_input_exit", "other"]
        Why the session ended. ``"prompt_input_exit"`` is the user
        pressing Ctrl-D or similar at the prompt.
    """

    HOOK_EVENT_NAME: ClassVar[Literal["SessionEnd"]] = "SessionEnd"

    reason: SessionEndReason

    def __post_init__(self) -> None:
        """Validate the ``reason`` field against its ``Literal`` values."""
        _validate_literal("reason", self.reason, SessionEndReason)


_EVENT_TYPES: Final[dict[str, type[HookEvent]]] = {
    "PreToolUse": PreToolUseEvent,
    "PostToolUse": PostToolUseEvent,
    "UserPromptSubmit": UserPromptSubmitEvent,
    "Notification": NotificationEvent,
    "Stop": StopEvent,
    "SubagentStop": SubagentStopEvent,
    "PreCompact": PreCompactEvent,
    "SessionStart": SessionStartEvent,
    "SessionEnd": SessionEndEvent,
}


def parse_event(data: Mapping[str, object], *, strict: bool = False) -> HookEvent:
    """Build a :class:`HookEvent` from its dict representation.

    Dispatches on the ``hook_event_name`` discriminator and parses the
    ``timestamp`` string back into a :class:`datetime.datetime`.

    Forward-compatibility: unknown top-level fields on the payload are
    **not** fatal by default — they are preserved on
    :attr:`HookEvent.extras` and a :class:`SchemaWarning` is emitted so
    schema drift is visible without rejecting otherwise-valid events.
    Callers who want the old strict behaviour can pass ``strict=True``.

    Parameters
    ----------
    data : Mapping[str, object]
        JSON-shaped mapping, typically parsed from a hook-stream log.
    strict : bool, optional
        When ``True``, unknown fields or an unknown
        ``hook_event_name`` raise :class:`SchemaError`. When ``False``
        (the default), unknown fields are stashed in ``extras`` and
        unknown discriminators still raise (there is no way to build a
        typed event with no shape information).

    Returns
    -------
    HookEvent
        One of the nine concrete subclasses, picked by ``hook_event_name``.

    Raises
    ------
    SchemaError
        If ``hook_event_name`` is missing, has an unknown value, or any
        required field is absent / has the wrong type; also raised on
        unknown field names when ``strict=True``.

    Examples
    --------
    >>> from datetime import datetime, timezone
    >>> event = parse_event(
    ...     {
    ...         "hook_event_name": "UserPromptSubmit",
    ...         "session_id": "s1",
    ...         "cwd": "/tmp",
    ...         "timestamp": "2026-12-19T19:00:00+00:00",
    ...         "prompt": "hi",
    ...     }
    ... )
    >>> isinstance(event, UserPromptSubmitEvent)
    True
    >>> event.prompt
    'hi'
    """
    event_name = data.get("hook_event_name")
    if not isinstance(event_name, str):
        raise SchemaError(
            f"Hook event payload missing or malformed 'hook_event_name' field; "
            f"got {event_name!r}. Expected one of: {sorted(_EVENT_TYPES)}."
        )
    cls = _EVENT_TYPES.get(event_name)
    if cls is None:
        raise SchemaError(
            f"Unknown hook event name {event_name!r}. Expected one of: {sorted(_EVENT_TYPES)}."
        )
    return _construct(cls, data, strict=strict)


def _construct(cls: type[HookEvent], data: Mapping[str, object], *, strict: bool) -> HookEvent:
    """Instantiate ``cls`` from a raw payload, honouring the strict flag."""
    allowed = {f.name for f in fields(cls)} - {"extras"}
    kwargs: dict[str, object] = {}
    extras: dict[str, object] = {}
    for key, value in data.items():
        if key == "hook_event_name":
            continue
        if key in allowed:
            kwargs[key] = _parse_timestamp(value) if key == "timestamp" else value
        else:
            extras[key] = value
    if extras:
        if strict:
            raise SchemaError(
                f"Unknown fields on {cls.HOOK_EVENT_NAME} event: {sorted(extras)}. "
                f"Known fields: {sorted(allowed)}."
            )
        warnings.warn(
            f"{cls.HOOK_EVENT_NAME} event carries fields fieldscope does not "
            f"currently model: {sorted(extras)}. They are preserved on "
            f"HookEvent.extras; pass strict=True to reject instead.",
            SchemaWarning,
            stacklevel=4,
        )
    kwargs["extras"] = extras
    try:
        return cls(**kwargs)  # type: ignore[arg-type]
    except TypeError as exc:
        raise SchemaError(
            f"Invalid payload for {cls.HOOK_EVENT_NAME} event: {exc}. "
            f"Required fields: {sorted(allowed)}."
        ) from exc


def _parse_timestamp(value: object) -> datetime:
    """Parse an ISO 8601 ``timestamp`` field, raising :class:`SchemaError` on failure."""
    if not isinstance(value, str):
        raise SchemaError(f"'timestamp' must be an ISO 8601 string, got {type(value).__name__}.")
    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise SchemaError(
            f"Malformed timestamp {value!r}; expected ISO 8601 (e.g. "
            f"'2026-12-19T19:00:00+00:00'). Underlying error: {exc}."
        ) from exc


def _validate_literal(field_name: str, value: object, literal_type: object) -> None:
    """Enforce a ``Literal`` constraint at runtime, raising :class:`SchemaError` on mismatch.

    Python does not enforce :class:`typing.Literal` at construction time;
    dataclasses with ``Literal`` fields need a ``__post_init__`` guard if
    the library promises to reject invalid values.
    """
    allowed = get_args(literal_type)
    if value not in allowed:
        raise SchemaError(f"Field {field_name!r} must be one of {list(allowed)}, got {value!r}.")


__all__ = [
    "HookEvent",
    "HookEventName",
    "NotificationEvent",
    "PostToolUseEvent",
    "PreCompactEvent",
    "PreCompactTrigger",
    "PreToolUseEvent",
    "SessionEndEvent",
    "SessionEndReason",
    "SessionStartEvent",
    "SessionStartSource",
    "StopEvent",
    "SubagentStopEvent",
    "UserPromptSubmitEvent",
    "parse_event",
]
