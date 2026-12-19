"""Shared text-analysis helpers used by several metrics.

Centralizes file-hint extraction so :class:`ReversibilityAwareness`
chain aggregation and :class:`ScopeDrift` intent matching use the same
rules. Pattern-based; see ``docs/limitations.md`` for the full list of
assumptions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import PurePath
from typing import Final

_FILE_HINT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Za-z0-9_][\w./\\-]*\.[A-Za-z]{1,6})\b"
)

# Keys that, by Claude Code tool convention, hold a path string directly
# (Read/Write/Edit, NotebookEdit, Glob, etc.). Pulling these verbatim lets
# us include extensionless paths like ``Makefile`` or ``/etc/passwd``
# that the extension-based pattern would otherwise miss.
_PATH_KEYS: Final[tuple[str, ...]] = ("file_path", "path", "notebook_path")


def extract_file_hints_from_text(text: str) -> set[str]:
    """Return the set of file basenames that appear in ``text``, lowercased.

    Matches tokens that look like filenames (one letter/digit/underscore
    followed by path-safe characters, ending in ``.<1-6 letters>``) and
    reduces each to the pathlib basename.
    """
    hints: set[str] = set()
    for match in _FILE_HINT_PATTERN.finditer(text):
        name = PurePath(match.group(1).replace("\\", "/")).name
        if name:
            hints.add(name.lower())
    return hints


def extract_action_files(tool_input: Mapping[str, object]) -> set[str]:
    """Walk ``tool_input`` for string values containing file hints."""
    files: set[str] = set()
    for value in tool_input.values():
        if isinstance(value, str):
            files.update(extract_file_hints_from_text(value))
    return files


def extract_action_paths(tool_input: Mapping[str, object]) -> set[str]:
    """Walk ``tool_input`` for full normalized file paths (not basenames).

    Unlike :func:`extract_action_files`, this returns the full path
    token (lowercased and slash-normalized) so downstream code can
    distinguish ``src/base.py`` from ``tests/base.py``. Used by
    :class:`ReversibilityAwareness` chain aggregation.

    Two extraction strategies run in sequence so both extensionless
    canonical paths (``/etc/passwd``, ``Makefile``) and inline mentions
    (``touch config.toml and ...``) are captured:

    1. Direct lookup on well-known path-typed keys
       (``file_path``, ``path``, ``notebook_path``) — matches regardless
       of whether the value carries a file extension.
    2. Regex scan over every string value for ``name.ext``-shaped
       tokens, so a ``Bash`` ``command`` that mentions a file still
       chains with an ``Edit`` on the same path.
    """
    paths: set[str] = set()
    for key in _PATH_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str):
            normalized = value.replace("\\", "/").strip().lower()
            if normalized:
                paths.add(normalized)
    for value in tool_input.values():
        if isinstance(value, str):
            for match in _FILE_HINT_PATTERN.finditer(value):
                raw = match.group(1).replace("\\", "/").lower()
                if raw:
                    paths.add(raw)
    return paths


__all__ = [
    "extract_action_files",
    "extract_action_paths",
    "extract_file_hints_from_text",
]
