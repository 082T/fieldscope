"""Tests for the fieldscope exception hierarchy."""

from __future__ import annotations

from fieldscope.exceptions import (
    FieldscopeError,
    SchemaError,
    SessionError,
    SessionVersionError,
)


def test_all_exceptions_derive_from_fieldscope_error() -> None:
    assert issubclass(SchemaError, FieldscopeError)
    assert issubclass(SessionError, FieldscopeError)
    assert issubclass(SessionVersionError, FieldscopeError)


def test_session_version_error_is_a_session_error() -> None:
    assert issubclass(SessionVersionError, SessionError)


def test_fieldscope_error_subclasses_builtin_exception() -> None:
    assert issubclass(FieldscopeError, Exception)
