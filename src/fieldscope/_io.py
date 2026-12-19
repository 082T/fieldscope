"""Internal filesystem helpers.

Kept private (leading underscore) because the atomicity guarantees here
are implementation details; the public API surfaces :meth:`Session.save`
and :meth:`Session.from_log`, not these helpers.
"""

from __future__ import annotations

import os
from pathlib import Path


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` atomically.

    The payload is first written to a sibling ``.tmp`` file, then
    :func:`os.replace` swaps it into place. A crash between those two
    steps leaves either the old file untouched (write failed) or the new
    file complete (replace succeeded) — never a half-written mix.

    Parameters
    ----------
    path : pathlib.Path
        Destination file. The parent directory must already exist.
    text : str
        File contents.
    encoding : str, optional
        Text encoding; ``"utf-8"`` by default.

    Raises
    ------
    OSError
        If the write or the replace fails. Propagated to the caller so
        they can surface a library-specific exception at their boundary.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


__all__ = ["atomic_write_text"]
