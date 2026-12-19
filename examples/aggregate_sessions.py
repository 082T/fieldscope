"""Aggregate several session reports with bootstrap confidence intervals.

Walks the fixtures directory, computes per-session reports, then
composes an :class:`AggregateReport` and prints its markdown summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fieldscope import AggregateReport, Session, SessionReport
from fieldscope.metrics import CorrectionCascade, ReversibilityAwareness

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def main(argv: list[str] | None = None) -> int:
    """Aggregate every ``session_*.json`` under the target directory."""
    args = argv if argv is not None else sys.argv[1:]
    fixture_dir = Path(args[0]) if args else FIXTURE_DIR
    reports: list[SessionReport] = []
    for session_path in sorted(fixture_dir.glob("session_*.json")):
        session = Session.from_log(session_path)
        reports.append(
            SessionReport.compute(
                session,
                metrics=[ReversibilityAwareness(), CorrectionCascade()],
            )
        )
    aggregate = AggregateReport.compute(
        reports,
        confidence=0.95,
        n_bootstrap=500,
        random_seed=0,
    )
    sys.stdout.write(aggregate.to_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover — tested via main(argv=...)
    raise SystemExit(main())
