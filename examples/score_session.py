"""Score one session log and print a markdown report.

Point at any fieldscope session JSON file. Defaults to a fixture that
ships with the repo so this runs out of the box.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fieldscope import Session, SessionReport
from fieldscope.metrics import (
    CorrectionCascade,
    ReversibilityAwareness,
    ScopeDrift,
    SilentAssumption,
)

DEFAULT_FIXTURE = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "session_with_corrections.json"
)


def main(argv: list[str] | None = None) -> int:
    """Load the session at ``argv[0]`` (or the default fixture) and print its report."""
    args = argv if argv is not None else sys.argv[1:]
    session_path = Path(args[0]) if args else DEFAULT_FIXTURE
    session = Session.from_log(session_path)
    report = SessionReport.compute(
        session,
        metrics=[
            ReversibilityAwareness(),
            CorrectionCascade(),
            ScopeDrift(),
            SilentAssumption(),
        ],
    )
    sys.stdout.write(report.to_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover — tested via main(argv=...)
    raise SystemExit(main())
