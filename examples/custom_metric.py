"""Write and plug in a custom fieldscope metric.

The Metric ABC asks for one method (:meth:`score`) and one class
attribute (:attr:`metric_id`); everything else is free. Here we count
how many distinct Claude Code tools appear in a session.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fieldscope import Metric, MetricResult, Session, SessionReport
from fieldscope.events import PreToolUseEvent

DEFAULT_FIXTURE = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "session_with_tool_use.json"
)


class UniqueToolCount(Metric):
    """Number of distinct tool names Claude Code invoked in the session."""

    metric_id = "unique_tool_count"

    def score(self, session: Session) -> MetricResult:
        """Return the cardinality of unique tool names invoked in ``session``."""
        tools = {event.tool_name for event in session if isinstance(event, PreToolUseEvent)}
        return MetricResult(
            metric_id=self.metric_id,
            value=float(len(tools)),
            details={"tools": sorted(tools)},
        )


def main(argv: list[str] | None = None) -> int:
    """Score the session at ``argv[0]`` with the custom metric."""
    args = argv if argv is not None else sys.argv[1:]
    session_path = Path(args[0]) if args else DEFAULT_FIXTURE
    session = Session.from_log(session_path)
    report = SessionReport.compute(session, metrics=[UniqueToolCount()])
    sys.stdout.write(report.to_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover — tested via main(argv=...)
    raise SystemExit(main())
