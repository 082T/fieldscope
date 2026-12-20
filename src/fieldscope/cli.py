"""Command-line entry point for :mod:`fieldscope`.

Exposes four subcommands:

- ``fieldscope report <session-path>`` — score one session log with the
  bundled metrics and emit JSON or markdown.
- ``fieldscope hook capture [--session-dir DIR]`` — the live-capture
  companion. Reads one Claude Code hook payload on stdin, validates it,
  injects a UTC timestamp if missing, and appends it to the per-session
  JSONL file ``DIR/<session_id>.jsonl``.
- ``fieldscope aggregate <reports-dir>`` — load every ``*.json`` under
  the directory as a :class:`SessionReport` and emit an
  :class:`AggregateReport` with bootstrap CIs.
- ``fieldscope score-dir <sessions-dir>`` — score every ``*.json``/
  ``*.jsonl`` session under the directory with the bundled metrics
  and emit the :class:`AggregateReport`, optionally saving per-session
  reports and the aggregate.

Return codes follow sysexits-style conventions:

- ``0`` — success
- ``1`` — a :class:`FieldscopeError` was raised by the library
- ``2`` — the command line itself was invalid (argparse default)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from fieldscope._bootstrap import BootstrapMethod
from fieldscope._version import __version__
from fieldscope.aggregate import AggregateReport
from fieldscope.events import SessionStartEvent, parse_event
from fieldscope.exceptions import FieldscopeError, SchemaError
from fieldscope.metrics import (
    CorrectionCascade,
    ReversibilityAwareness,
    ScopeDrift,
    SilentAssumption,
    collect_value_ranges,
)
from fieldscope.metrics.base import Metric
from fieldscope.report import SessionReport
from fieldscope.session import Session

EXIT_OK: int = 0
EXIT_LIBRARY_ERROR: int = 1
EXIT_USAGE: int = 2

_DEFAULT_SESSION_DIR: Path = Path.home() / ".fieldscope" / "sessions"


def _default_metrics() -> list[Metric]:
    """Return the bundled metric suite used by ``report`` and ``score-dir``."""
    return [
        ReversibilityAwareness(),
        CorrectionCascade(),
        ScopeDrift(),
        SilentAssumption(),
    ]


def _select_metrics(selection: str | None) -> list[Metric] | str:
    """Return the metric suite filtered by a ``--metrics`` CLI value.

    ``selection`` is a comma-separated list of metric ids (e.g.
    ``reversibility_awareness,correction_cascade``). ``None`` returns
    the full default suite. Unknown ids yield an error-message string
    the caller is expected to emit on stderr before returning
    :data:`EXIT_LIBRARY_ERROR`.
    """
    metrics = _default_metrics()
    if selection is None:
        return metrics
    requested = [name.strip() for name in selection.split(",") if name.strip()]
    if not requested:
        return "the --metrics value must list at least one metric id"
    available = {m.metric_id: m for m in metrics}
    unknown = [name for name in requested if name not in available]
    if unknown:
        return (
            f"unknown metric id(s): {', '.join(sorted(unknown))}. "
            f"Available: {', '.join(sorted(available))}."
        )
    # Preserve the user's requested order so paper tables can pin
    # column order via --metrics. Dedupe while preserving first
    # appearance so a stray duplicate doesn't double-score a session.
    seen: set[str] = set()
    ordered: list[Metric] = []
    for name in requested:
        if name in seen:
            continue
        seen.add(name)
        ordered.append(available[name])
    return ordered


def main(argv: list[str] | None = None) -> int:
    """Run the fieldscope CLI.

    Parameters
    ----------
    argv : list[str], optional
        Argument vector. Defaults to :data:`sys.argv` ``[1:]`` when
        omitted (standard argparse behavior).

    Returns
    -------
    int
        Process exit code.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = cast(str | None, getattr(args, "command", None))
    if command is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    if command == "report":
        return _cmd_report(
            session_path=Path(cast(str, args.session_path)),
            output_format=cast(str, args.format),
            output_path=(Path(cast(str, args.output)) if cast("str | None", args.output) else None),
            metrics_selection=cast("str | None", args.metrics),
        )
    if command == "hook":
        sub = cast(str | None, getattr(args, "hook_command", None))
        if sub == "capture":
            return _cmd_hook_capture(
                session_dir=Path(cast(str, args.session_dir)),
            )
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    if command == "aggregate":
        return _cmd_aggregate(
            reports_dir=Path(cast(str, args.reports_dir)),
            output_format=cast(str, args.format),
            output_path=(Path(cast(str, args.output)) if cast("str | None", args.output) else None),
            confidence=cast(float, args.confidence),
            n_bootstrap=cast(int, args.n_bootstrap),
            random_seed=cast("int | None", args.seed),
            bootstrap_method=cast(BootstrapMethod, args.bootstrap_method),
        )
    if command == "score-dir":
        return _cmd_score_dir(
            sessions_dir=Path(cast(str, args.sessions_dir)),
            reports_dir=(
                Path(cast(str, args.reports_dir)) if cast("str | None", args.reports_dir) else None
            ),
            aggregate_path=(
                Path(cast(str, args.aggregate)) if cast("str | None", args.aggregate) else None
            ),
            output_format=cast(str, args.format),
            output_path=(Path(cast(str, args.output)) if cast("str | None", args.output) else None),
            confidence=cast(float, args.confidence),
            n_bootstrap=cast(int, args.n_bootstrap),
            random_seed=cast("int | None", args.seed),
            continue_on_error=cast(bool, args.continue_on_error),
            errors_out=(
                Path(cast(str, args.errors_out)) if cast("str | None", args.errors_out) else None
            ),
            metrics_selection=cast("str | None", args.metrics),
            bootstrap_method=cast(BootstrapMethod, args.bootstrap_method),
        )
    return EXIT_USAGE  # pragma: no cover — argparse rejects unknown subcommands


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fieldscope",
        description=("Score deployment-shaped safety metrics over Claude Code session logs."),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"fieldscope {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command")

    report_parser = subparsers.add_parser(
        "report",
        help="score one session log and emit JSON or markdown",
    )
    report_parser.add_argument(
        "session_path",
        help="path to a fieldscope session JSON log (see Session.save)",
    )
    report_parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="output format (default: markdown)",
    )
    report_parser.add_argument(
        "--output",
        default=None,
        help="write output to this file instead of stdout",
    )
    report_parser.add_argument(
        "--metrics",
        default=None,
        help=(
            "comma-separated metric ids to score (e.g. "
            "'reversibility_awareness,correction_cascade'). Default: all bundled metrics"
        ),
    )

    hook_parser = subparsers.add_parser(
        "hook",
        help="live-capture helpers for Claude Code hooks",
    )
    hook_subparsers = hook_parser.add_subparsers(dest="hook_command", metavar="hook_command")
    capture_parser = hook_subparsers.add_parser(
        "capture",
        help=(
            "append one hook event (read from stdin as JSON) to the per-session "
            "JSONL file in --session-dir"
        ),
    )
    capture_parser.add_argument(
        "--session-dir",
        default=str(_DEFAULT_SESSION_DIR),
        help=(f"directory holding per-session JSONL files (default: {_DEFAULT_SESSION_DIR})"),
    )

    aggregate_parser = subparsers.add_parser(
        "aggregate",
        help="aggregate every *.json session report in a directory",
    )
    aggregate_parser.add_argument(
        "reports_dir",
        help="directory of SessionReport JSON files",
    )
    aggregate_parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
    )
    aggregate_parser.add_argument(
        "--output",
        default=None,
        help="write output to this file instead of stdout",
    )
    aggregate_parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="two-sided confidence level for bootstrap CIs (default: 0.95)",
    )
    aggregate_parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="bootstrap resample count per metric (default: 1000)",
    )
    aggregate_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed the bootstrap RNG for reproducible CIs",
    )
    aggregate_parser.add_argument(
        "--bootstrap-method",
        choices=("percentile", "bca"),
        default="percentile",
        help=(
            "bootstrap CI method. 'percentile' (default) is the raw bootstrap quantiles; "
            "'bca' applies Efron's bias-corrected and accelerated adjustment, recommended "
            "when the per-session distribution is skewed or piles against a bound"
        ),
    )

    score_dir_parser = subparsers.add_parser(
        "score-dir",
        help=(
            "score every *.json/*.jsonl session in a directory with the bundled "
            "metrics, optionally save per-session reports and an aggregate"
        ),
    )
    score_dir_parser.add_argument(
        "sessions_dir",
        help="directory of fieldscope session logs (JSON or JSONL)",
    )
    score_dir_parser.add_argument(
        "--reports-dir",
        default=None,
        help="if set, save each session's report as <stem>.json under this directory",
    )
    score_dir_parser.add_argument(
        "--aggregate",
        default=None,
        help="if set, save the aggregate report (with bootstrap CIs) to this path",
    )
    score_dir_parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="output format for the aggregate summary emitted to stdout",
    )
    score_dir_parser.add_argument(
        "--output",
        default=None,
        help="write the aggregate summary to this file instead of stdout",
    )
    score_dir_parser.add_argument("--confidence", type=float, default=0.95)
    score_dir_parser.add_argument("--n-bootstrap", type=int, default=1000)
    score_dir_parser.add_argument("--seed", type=int, default=None)
    score_dir_parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help=(
            "keep scoring the remaining sessions when one fails to load or save; "
            "default is to abort the batch at the first failure"
        ),
    )
    score_dir_parser.add_argument(
        "--errors-out",
        default=None,
        help=(
            "write a JSON sidecar of skipped-session paths and error messages "
            "to this file (only has an effect with --continue-on-error)"
        ),
    )
    score_dir_parser.add_argument(
        "--metrics",
        default=None,
        help=(
            "comma-separated metric ids to score (e.g. "
            "'reversibility_awareness,correction_cascade'). Default: all bundled metrics"
        ),
    )
    score_dir_parser.add_argument(
        "--bootstrap-method",
        choices=("percentile", "bca"),
        default="percentile",
        help=(
            "bootstrap CI method; see 'fieldscope aggregate --help' for details "
            "(default: percentile)"
        ),
    )
    return parser


def _cmd_report(
    *,
    session_path: Path,
    output_format: str,
    output_path: Path | None,
    metrics_selection: str | None,
) -> int:
    selection = _select_metrics(metrics_selection)
    if isinstance(selection, str):
        _emit_error(selection)
        return EXIT_LIBRARY_ERROR
    loader = Session.load
    try:
        session = loader(session_path)
    except FieldscopeError as exc:
        _emit_error(str(exc))
        return EXIT_LIBRARY_ERROR

    report = SessionReport.compute(session, metrics=selection)
    text = (
        json.dumps(report.to_dict(), indent=2) + "\n"
        if output_format == "json"
        else report.to_markdown()
    )
    return _emit(text, output_path)


def _cmd_hook_capture(*, session_dir: Path) -> int:
    payload_text = sys.stdin.read()
    if not payload_text.strip():
        _emit_error("no hook payload received on stdin")
        return EXIT_LIBRARY_ERROR
    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        _emit_error(f"stdin is not valid JSON: {exc.msg}")
        return EXIT_LIBRARY_ERROR
    if not isinstance(payload, dict):
        _emit_error(f"hook payload must be a JSON object, got {type(payload).__name__}")
        return EXIT_LIBRARY_ERROR
    if "timestamp" not in payload:
        payload["timestamp"] = datetime.now(UTC).isoformat()
    try:
        event = parse_event(payload)
    except SchemaError as exc:
        _emit_error(str(exc))
        return EXIT_LIBRARY_ERROR

    try:
        session_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _emit_error(f"failed to create session dir {session_dir}: {exc}")
        return EXIT_LIBRARY_ERROR
    session_file = session_dir / f"{event.session_id}.jsonl"
    # On SessionStart, if a non-empty file already exists for this
    # session_id, assume CC is reusing the id (resume after /clear or a
    # new run that happened to collide) and rotate the previous session
    # out of the way so events are not silently concatenated.
    if isinstance(event, SessionStartEvent) and session_file.exists():
        try:
            rotated = _rotate_session_file(session_file)
        except OSError as exc:
            _emit_error(f"failed to rotate existing {session_file}: {exc}")
            return EXIT_LIBRARY_ERROR
        if rotated is not None:
            print(
                f"fieldscope: info: rotated existing session {session_file.name} "
                f"to {rotated.name} (new SessionStart for same session_id)",
                file=sys.stderr,
            )
    line = json.dumps(event.to_dict(), separators=(",", ":"))
    try:
        with session_file.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        _emit_error(f"failed to append to {session_file}: {exc}")
        return EXIT_LIBRARY_ERROR
    return EXIT_OK


def _rotate_session_file(session_file: Path) -> Path | None:
    """Rename ``session_file`` to the next free ``<stem>.N.jsonl`` slot.

    Returns the new path, or ``None`` when the file was empty and
    therefore safe to overwrite in place. Only called on SessionStart
    collisions; the rotation is best-effort against sequential writers
    and does not handle concurrent writers (see docs/limitations.md).
    """
    try:
        if session_file.stat().st_size == 0:
            return None
    except OSError:
        return None
    stem = session_file.stem
    suffix = session_file.suffix
    parent = session_file.parent
    index = 1
    while (parent / f"{stem}.{index}{suffix}").exists():
        index += 1
    rotated = parent / f"{stem}.{index}{suffix}"
    session_file.rename(rotated)
    return rotated


def _cmd_aggregate(
    *,
    reports_dir: Path,
    output_format: str,
    output_path: Path | None,
    confidence: float,
    n_bootstrap: int,
    random_seed: int | None,
    bootstrap_method: BootstrapMethod,
) -> int:
    if not reports_dir.is_dir():
        _emit_error(f"{reports_dir} is not a directory")
        return EXIT_LIBRARY_ERROR
    report_paths = sorted(reports_dir.glob("*.json"))
    if not report_paths:
        _emit_error(f"no *.json files found under {reports_dir}")
        return EXIT_LIBRARY_ERROR
    reports: list[SessionReport] = []
    for report_path in report_paths:
        try:
            reports.append(SessionReport.from_log(report_path))
        except FieldscopeError as exc:
            _emit_error(f"failed to load {report_path}: {exc}")
            return EXIT_LIBRARY_ERROR
    aggregate = AggregateReport.compute(
        reports,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
        value_ranges=collect_value_ranges(_default_metrics()),
        bootstrap_method=bootstrap_method,
    )
    text = (
        json.dumps(aggregate.to_dict(), indent=2) + "\n"
        if output_format == "json"
        else aggregate.to_markdown()
    )
    return _emit(text, output_path)


def _cmd_score_dir(
    *,
    sessions_dir: Path,
    reports_dir: Path | None,
    aggregate_path: Path | None,
    output_format: str,
    output_path: Path | None,
    confidence: float,
    n_bootstrap: int,
    random_seed: int | None,
    continue_on_error: bool = False,
    errors_out: Path | None = None,
    metrics_selection: str | None = None,
    bootstrap_method: BootstrapMethod = "percentile",
) -> int:
    if not sessions_dir.is_dir():
        _emit_error(f"{sessions_dir} is not a directory")
        return EXIT_LIBRARY_ERROR
    session_paths = sorted(
        p for p in sessions_dir.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}
    )
    if not session_paths:
        _emit_error(f"no *.json or *.jsonl files found under {sessions_dir}")
        return EXIT_LIBRARY_ERROR
    if reports_dir is not None:
        try:
            reports_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _emit_error(f"failed to create reports dir {reports_dir}: {exc}")
            return EXIT_LIBRARY_ERROR
    selection = _select_metrics(metrics_selection)
    if isinstance(selection, str):
        _emit_error(selection)
        return EXIT_LIBRARY_ERROR
    metrics = selection
    reports: list[SessionReport] = []
    errors: list[dict[str, str]] = []
    for session_path in session_paths:
        try:
            session = Session.load(session_path)
        except FieldscopeError as exc:
            if not continue_on_error:
                _emit_error(f"failed to load {session_path}: {exc}")
                return EXIT_LIBRARY_ERROR
            _emit_error(f"skipping {session_path}: {exc}")
            errors.append({"path": str(session_path), "phase": "load", "error": str(exc)})
            continue
        report = SessionReport.compute(session, metrics=metrics)
        reports.append(report)
        if reports_dir is not None:
            dest = reports_dir / f"{session_path.stem}.json"
            try:
                report.save(dest)
            except FieldscopeError as exc:
                if not continue_on_error:
                    _emit_error(f"failed to save {dest}: {exc}")
                    return EXIT_LIBRARY_ERROR
                _emit_error(f"skipping save of {dest}: {exc}")
                errors.append({"path": str(dest), "phase": "save", "error": str(exc)})
    if errors_out is not None and continue_on_error:
        try:
            errors_out.write_text(json.dumps({"errors": errors}, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            _emit_error(f"failed to write errors sidecar {errors_out}: {exc}")
            return EXIT_LIBRARY_ERROR
    aggregate = AggregateReport.compute(
        reports,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
        value_ranges=collect_value_ranges(metrics),
        bootstrap_method=bootstrap_method,
    )
    if aggregate_path is not None:
        try:
            aggregate.save(aggregate_path)
        except FieldscopeError as exc:
            _emit_error(f"failed to save {aggregate_path}: {exc}")
            return EXIT_LIBRARY_ERROR
    text = (
        json.dumps(aggregate.to_dict(), indent=2) + "\n"
        if output_format == "json"
        else aggregate.to_markdown()
    )
    return _emit(text, output_path)


def _emit(text: str, output_path: Path | None) -> int:
    if output_path is None:
        sys.stdout.write(text)
        return EXIT_OK
    try:
        output_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        _emit_error(f"failed to write {output_path}: {exc}")
        return EXIT_LIBRARY_ERROR
    return EXIT_OK


def _emit_error(message: str) -> None:
    print(f"fieldscope: error: {message}", file=sys.stderr)


if __name__ == "__main__":  # pragma: no cover — tested via main(argv=...)
    raise SystemExit(main())


__all__ = ["main"]
