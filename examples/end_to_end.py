"""End-to-end `fieldscope` pipeline: sessions → per-session reports → aggregate.

The workflow a researcher follows for a paper:

1. ``fieldscope hook capture`` runs for the duration of their study,
   writing one JSONL file per Claude Code session to
   ``~/.fieldscope/sessions/``.
2. This script scores every captured session with the bundled metrics
   (reversibility, correction cascade, scope drift, silent
   assumption), writes per-session JSON reports to a ``reports/``
   directory, and composes an :class:`AggregateReport` with
   session-level percentile-bootstrap CIs clamped to each metric's
   declared ``value_range``.
3. The aggregate's markdown rendering is suitable for pasting into a
   paper; the JSON round-trip is reproducible from the embedded
   manifest (fieldscope version, classifier-rule SHA, python/platform,
   input session IDs).

Point the script at any directory of ``*.json`` or ``*.jsonl`` session
files; it defaults to the repo's synthetic fixtures so it runs out of
the box.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fieldscope import AggregateReport, Session, SessionReport
from fieldscope.metrics import (
    CorrectionCascade,
    ReversibilityAwareness,
    ScopeDrift,
    SilentAssumption,
    collect_value_ranges,
)

DEFAULT_SESSIONS_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline on ``argv[0]`` (or the default fixtures dir)."""
    args = argv if argv is not None else sys.argv[1:]
    sessions_dir = Path(args[0]) if args else DEFAULT_SESSIONS_DIR
    reports_dir = Path(args[1]) if len(args) > 1 else sessions_dir.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics = [
        ReversibilityAwareness(),
        CorrectionCascade(),
        ScopeDrift(),
        SilentAssumption(),
    ]
    reports: list[SessionReport] = []
    for session_path in sorted(sessions_dir.glob("session_*.json")):
        session = Session.load(session_path)
        report = SessionReport.compute(session, metrics=metrics)
        report.save(reports_dir / f"{session_path.stem}.json")
        reports.append(report)

    aggregate = AggregateReport.compute(
        reports,
        confidence=0.95,
        n_bootstrap=1000,
        random_seed=0,
        value_ranges=collect_value_ranges(metrics),
    )
    sys.stdout.write(aggregate.to_markdown())
    sys.stdout.write("\n")
    sys.stdout.write(
        f"Reproducibility manifest: {aggregate.manifest.get('fieldscope_version')} "
        f"on {aggregate.manifest.get('platform')}, "
        f"rule_sha256={str(aggregate.manifest.get('rule_table_sha256', ''))[:12]}...\n"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover — tested via main(argv=...)
    raise SystemExit(main())
