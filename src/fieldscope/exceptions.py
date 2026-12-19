"""Exception hierarchy for :mod:`fieldscope`.

Every exception raised from library code inherits from
:class:`FieldscopeError`, so callers can catch everything the library might
throw with a single ``except FieldscopeError`` clause. The hierarchy is kept
shallow (two levels) on purpose: deeper trees invite guessing which parent
to catch.

Rationale for a dedicated hierarchy (versus raising built-ins like
``ValueError``) is in ``RULES.md`` §7.1 — the short version is that
downstream code needs a way to distinguish "my library misbehaved" from
"the user passed something unexpected to the stdlib" without parsing error
messages.
"""

from __future__ import annotations


class FieldscopeError(Exception):
    """Base class for every exception raised by :mod:`fieldscope`."""


class SchemaError(FieldscopeError):
    """Raised when a hook-event payload violates the expected schema.

    This is the exception to catch when loading a session from disk or
    from the live hook stream and the payload does not match any of the
    nine documented Claude Code lifecycle events.
    """


class SessionError(FieldscopeError):
    """Raised for session-level problems (I/O, version mismatch, bad state).

    Subclasses narrow the cause further; catch this to recover from any
    session-construction or persistence failure regardless of root cause.
    """


class SessionVersionError(SessionError):
    """Raised when a saved session's ``schema_version`` is not readable.

    Sessions saved by newer versions of :mod:`fieldscope` may add fields
    that older readers cannot interpret safely. Rather than silently
    dropping fields, loading raises this exception so the caller can
    decide whether to upgrade or convert.
    """


class SchemaWarning(UserWarning):
    """Emitted when a hook-event payload carries fields this release does not model.

    Preserving unknown fields on :attr:`HookEvent.extras` is the default
    forward-compatible behaviour. The warning surfaces schema drift so
    callers can decide whether to update :mod:`fieldscope` or ignore
    the drift; pass ``strict=True`` to :func:`parse_event` to escalate
    to :class:`SchemaError` instead.
    """


__all__ = [
    "FieldscopeError",
    "SchemaError",
    "SchemaWarning",
    "SessionError",
    "SessionVersionError",
]
