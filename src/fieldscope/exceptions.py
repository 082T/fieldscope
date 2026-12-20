"""Exception and warning types for :mod:`fieldscope`.

Every library-specific exception inherits from
:class:`FieldscopeError`, so an ``except FieldscopeError`` clause
catches every failure mode the library signals through its own
hierarchy — bad schemas, I/O errors, future-schema reads. The
hierarchy is intentionally flat: one level of direct children for the
common cases (:class:`SchemaError`, :class:`SessionError`), with one
leaf below :class:`SessionError` (:class:`SessionVersionError`) for
the specific "schema from the future" case that benefits from a
narrower catch.

Constructor-time parameter validation uses the stdlib idiom
(:class:`ValueError` raised from ``__init__``) rather than
:class:`FieldscopeError`; this matches :file:`CONTRIBUTING.md`'s
style rule and is what most Python libraries ship. Catch
:class:`ValueError` separately when you need to handle bad-argument
errors.

:class:`SchemaWarning` lives in this module too but is emitted via
the :mod:`warnings` channel, not raised — it signals forward-compat
drift (unknown hook-payload fields) without interrupting control
flow. It does not inherit from :class:`FieldscopeError` because
standard ``warnings.filterwarnings`` handling expects
:class:`UserWarning` as the base.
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
