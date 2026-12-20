"""Tests for the `fieldscope` CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from fieldscope import Session, SessionReport
from fieldscope._version import __version__
from fieldscope.cli import EXIT_LIBRARY_ERROR, EXIT_OK, EXIT_USAGE, main
from fieldscope.metrics import ReversibilityAwareness


def test_version_flag_prints_version_and_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["--version"])
    assert info.value.code == 0
    captured = capsys.readouterr()
    assert __version__ in captured.out


def test_no_subcommand_prints_help_and_returns_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main([])
    assert rc == EXIT_USAGE
    captured = capsys.readouterr()
    assert "usage" in captured.err.lower()


def test_report_command_on_fixture_emits_markdown(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["report", str(fixtures_dir / "session_with_tool_use.json")])
    assert rc == EXIT_OK
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "s-tooluse" in captured.out
    assert "reversibility_awareness" in captured.out


def test_report_command_with_json_format_emits_valid_json(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "report",
            str(fixtures_dir / "session_minimal.json"),
            "--format",
            "json",
        ]
    )
    assert rc == EXIT_OK
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["session_id"] == "s-minimal"
    assert payload["results"][0]["metric_id"] == "reversibility_awareness"


def test_report_command_with_output_file_writes_to_disk(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "report.md"
    rc = main(
        [
            "report",
            str(fixtures_dir / "session_minimal.json"),
            "--output",
            str(output),
        ]
    )
    assert rc == EXIT_OK
    assert output.exists()
    text = output.read_text(encoding="utf-8")
    assert "s-minimal" in text
    # Nothing printed to stdout when --output is used
    captured = capsys.readouterr()
    assert captured.out == ""


def test_report_command_missing_file_returns_library_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["report", str(tmp_path / "nope.json")])
    assert rc == EXIT_LIBRARY_ERROR
    captured = capsys.readouterr()
    assert "fieldscope: error:" in captured.err


def test_report_command_with_malformed_fixture_returns_library_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    rc = main(["report", str(broken)])
    assert rc == EXIT_LIBRARY_ERROR
    captured = capsys.readouterr()
    assert "fieldscope: error:" in captured.err


# -------- hook capture --------


def _hook_payload() -> dict[str, object]:
    return {
        "hook_event_name": "PreToolUse",
        "session_id": "s-live-123",
        "cwd": "/home/user/project",
        "transcript_path": None,
        "tool_name": "Read",
        "tool_input": {"file_path": "/home/user/project/README.md"},
    }


def test_hook_capture_appends_event_to_per_session_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_hook_payload())))
    rc = main(["hook", "capture", "--session-dir", str(tmp_path)])
    assert rc == EXIT_OK
    target = tmp_path / "s-live-123.jsonl"
    assert target.exists()
    line = target.read_text(encoding="utf-8").strip()
    data = json.loads(line)
    assert data["hook_event_name"] == "PreToolUse"
    # Timestamp was auto-injected because the payload lacked one
    assert "timestamp" in data


def test_hook_capture_preserves_provided_timestamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _hook_payload()
    payload["timestamp"] = "2026-12-19T19:00:00+00:00"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    rc = main(["hook", "capture", "--session-dir", str(tmp_path)])
    assert rc == EXIT_OK
    data = json.loads((tmp_path / "s-live-123.jsonl").read_text(encoding="utf-8").strip())
    assert data["timestamp"] == "2026-12-19T19:00:00+00:00"


def test_hook_capture_appends_second_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for prompt in ("first", "second"):
        payload = {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "s-live-abc",
            "cwd": "/tmp",
            "transcript_path": None,
            "prompt": prompt,
        }
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    target = tmp_path / "s-live-abc.jsonl"
    lines = target.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    reloaded = Session.from_jsonl(target)
    assert len(reloaded) == 2


def test_hook_capture_rejects_empty_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    rc = main(["hook", "capture", "--session-dir", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "no hook payload" in capsys.readouterr().err


def test_hook_capture_rejects_invalid_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("{not json"))
    rc = main(["hook", "capture", "--session-dir", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "not valid JSON" in capsys.readouterr().err


def test_hook_capture_rejects_non_object_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("[]"))
    rc = main(["hook", "capture", "--session-dir", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "JSON object" in capsys.readouterr().err


def test_hook_capture_rejects_malformed_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "s1",
        "cwd": "/tmp",
        # prompt missing
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(bad)))
    rc = main(["hook", "capture", "--session-dir", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "fieldscope: error:" in capsys.readouterr().err


def test_hook_subcommand_without_action_prints_help(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["hook"])
    assert rc == EXIT_USAGE
    assert "usage" in capsys.readouterr().err.lower()


def _session_start_payload(session_id: str) -> dict[str, object]:
    return {
        "hook_event_name": "SessionStart",
        "session_id": session_id,
        "cwd": "/tmp",
        "transcript_path": None,
        "source": "startup",
    }


def test_hook_capture_rotates_on_session_id_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # First SessionStart writes to <id>.jsonl, then a follow-up tool call appends.
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_session_start_payload("abc"))))
    assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps(_hook_payload() | {"session_id": "abc"}))
    )
    assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    original = tmp_path / "abc.jsonl"
    assert original.exists()
    assert len(original.read_text(encoding="utf-8").strip().splitlines()) == 2

    # A new SessionStart for the same session_id should rotate the old file
    # and start a fresh one.
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_session_start_payload("abc"))))
    assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    assert (tmp_path / "abc.1.jsonl").exists()
    # New current file has exactly the new SessionStart event
    assert len(original.read_text(encoding="utf-8").strip().splitlines()) == 1
    # Old (rotated) file preserved the prior two events
    rotated_lines = (tmp_path / "abc.1.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(rotated_lines) == 2
    # A rotation notice went to stderr
    assert "rotated existing" in capsys.readouterr().err


def test_hook_capture_does_not_rotate_when_existing_file_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "abc.jsonl").touch()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_session_start_payload("abc"))))
    assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    assert not (tmp_path / "abc.1.jsonl").exists()


def test_hook_capture_does_not_rotate_on_non_session_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seed a session file with some events.
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_session_start_payload("abc"))))
    assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    # Now send a PreToolUse with the same session_id — should NOT rotate.
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps(_hook_payload() | {"session_id": "abc"}))
    )
    assert main(["hook", "capture", "--session-dir", str(tmp_path)]) == EXIT_OK
    assert not (tmp_path / "abc.1.jsonl").exists()


# -------- aggregate --------


def _write_report(path: Path, session_id: str, value: float) -> None:
    session = Session(session_id=session_id, events=())
    report = SessionReport.compute(session, metrics=[ReversibilityAwareness()])
    # Overwrite the computed value so our aggregate tests have predictable numbers
    from fieldscope.metrics.base import MetricResult

    forced = SessionReport(
        session_id=session_id,
        results=(
            MetricResult(
                metric_id=ReversibilityAwareness.metric_id,
                value=value,
                details=dict(report.results[0].details),
            ),
        ),
    )
    forced.save(path)


def test_aggregate_command_summarizes_report_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for i, v in enumerate([0.0, 0.5, 1.0]):
        _write_report(tmp_path / f"report_{i}.json", f"s{i}", v)
    rc = main(["aggregate", str(tmp_path), "--seed", "0"])
    assert rc == EXIT_OK
    out = capsys.readouterr().out
    assert "Aggregate report" in out
    assert "reversibility_awareness" in out


def test_aggregate_command_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for i, v in enumerate([0.1, 0.9]):
        _write_report(tmp_path / f"report_{i}.json", f"s{i}", v)
    rc = main(["aggregate", str(tmp_path), "--format", "json", "--seed", "1"])
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_sessions"] == 2
    assert "reversibility_awareness" in payload["stats"]


def test_aggregate_command_writes_to_output_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_report(tmp_path / "report_1.json", "s1", 0.25)
    _write_report(tmp_path / "report_2.json", "s2", 0.75)
    out = tmp_path / "agg.md"
    rc = main(["aggregate", str(tmp_path), "--output", str(out), "--seed", "0"])
    assert rc == EXIT_OK
    assert out.exists()
    assert "Aggregate report" in out.read_text(encoding="utf-8")
    assert capsys.readouterr().out == ""


def test_aggregate_command_rejects_non_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope"
    rc = main(["aggregate", str(missing)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "not a directory" in capsys.readouterr().err


def test_aggregate_command_rejects_empty_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["aggregate", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "no *.json files" in capsys.readouterr().err


def test_aggregate_command_rejects_bad_report_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "bad.json"
    broken.write_text("{not json", encoding="utf-8")
    rc = main(["aggregate", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "failed to load" in capsys.readouterr().err


# -------- score-dir --------


def test_score_dir_on_fixtures_dir(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["score-dir", str(fixtures_dir), "--seed", "0"])
    assert rc == EXIT_OK
    out = capsys.readouterr().out
    assert "Aggregate report" in out
    assert "reversibility_awareness" in out
    assert "correction_cascade" in out
    assert "scope_drift" in out


def test_score_dir_saves_per_session_reports(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reports_dir = tmp_path / "reports"
    rc = main(
        [
            "score-dir",
            str(fixtures_dir),
            "--reports-dir",
            str(reports_dir),
            "--seed",
            "0",
        ]
    )
    assert rc == EXIT_OK
    saved = sorted(reports_dir.glob("*.json"))
    assert saved, "expected per-session reports to be saved"
    # Each saved report should round-trip as a SessionReport
    first = SessionReport.from_log(saved[0])
    assert first.results


def test_score_dir_saves_aggregate(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agg_path = tmp_path / "aggregate.json"
    rc = main(
        [
            "score-dir",
            str(fixtures_dir),
            "--aggregate",
            str(agg_path),
            "--format",
            "json",
            "--seed",
            "0",
        ]
    )
    assert rc == EXIT_OK
    assert agg_path.exists()
    payload = json.loads(agg_path.read_text(encoding="utf-8"))
    assert payload["n_sessions"] >= 1
    # Aggregate summary also printed to stdout
    assert "n_sessions" in capsys.readouterr().out


def test_score_dir_rejects_non_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["score-dir", str(tmp_path / "missing")])
    assert rc == EXIT_LIBRARY_ERROR
    assert "not a directory" in capsys.readouterr().err


def test_score_dir_rejects_empty_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["score-dir", str(tmp_path)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "no *.json" in capsys.readouterr().err


def test_score_dir_supports_jsonl_sessions(
    tool_use_session: Session, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    tool_use_session.to_jsonl(sessions_dir / "live.jsonl")
    rc = main(["score-dir", str(sessions_dir), "--seed", "0"])
    assert rc == EXIT_OK
    assert "Aggregate report" in capsys.readouterr().out


def test_score_dir_bad_session_file_is_a_library_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    (sessions_dir / "broken.json").write_text("{not json", encoding="utf-8")
    rc = main(["score-dir", str(sessions_dir)])
    assert rc == EXIT_LIBRARY_ERROR
    assert "failed to load" in capsys.readouterr().err


def test_score_dir_strict_mode_still_aborts_on_save_failure(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    good = fixtures_dir / "session_minimal.json"
    (sessions_dir / "good.json").write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
    reports_dir = tmp_path / "reports"
    # reports_dir exists as a FILE, not a directory — save() will fail.
    reports_dir.write_text("not a dir", encoding="utf-8")
    rc = main(
        [
            "score-dir",
            str(sessions_dir),
            "--reports-dir",
            str(reports_dir / "stem"),
            "--seed",
            "0",
        ]
    )
    assert rc == EXIT_LIBRARY_ERROR
    assert "failed to create reports dir" in capsys.readouterr().err


def test_score_dir_continue_on_error_handles_sidecar_write_failure(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # errors_out points at a directory, so write_text raises OSError.
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    (sessions_dir / "broken.json").write_text("{not json", encoding="utf-8")
    good = fixtures_dir / "session_minimal.json"
    (sessions_dir / "good.json").write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
    sidecar_blocker = tmp_path / "sidecar"
    sidecar_blocker.mkdir()
    rc = main(
        [
            "score-dir",
            str(sessions_dir),
            "--seed",
            "0",
            "--continue-on-error",
            "--errors-out",
            str(sidecar_blocker),
        ]
    )
    assert rc == EXIT_LIBRARY_ERROR
    assert "failed to write errors sidecar" in capsys.readouterr().err


def test_score_dir_continue_on_error_keeps_going_past_bad_files(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # One broken file + at least one good fixture → batch should
    # complete with an aggregate and the broken file reported via
    # stderr + errors sidecar.
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    (sessions_dir / "broken.json").write_text("{not json", encoding="utf-8")
    good = fixtures_dir / "session_minimal.json"
    (sessions_dir / "good.json").write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
    errors_sidecar = tmp_path / "errors.json"
    rc = main(
        [
            "score-dir",
            str(sessions_dir),
            "--seed",
            "0",
            "--continue-on-error",
            "--errors-out",
            str(errors_sidecar),
        ]
    )
    captured = capsys.readouterr()
    assert rc == EXIT_OK
    assert "Aggregate report" in captured.out
    assert "skipping" in captured.err
    sidecar = json.loads(errors_sidecar.read_text(encoding="utf-8"))
    assert any(e["phase"] == "load" and "broken.json" in e["path"] for e in sidecar["errors"])


# -------- --metrics flag --------


def test_report_metrics_flag_filters_to_requested_ids(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "report",
            str(fixtures_dir / "session_minimal.json"),
            "--format",
            "json",
            "--metrics",
            "reversibility_awareness",
        ]
    )
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    ids = [r["metric_id"] for r in payload["results"]]
    assert ids == ["reversibility_awareness"]


def test_report_metrics_flag_preserves_order_and_dedupes(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # User order is honored; duplicates collapse to the first occurrence.
    rc = main(
        [
            "report",
            str(fixtures_dir / "session_minimal.json"),
            "--format",
            "json",
            "--metrics",
            "correction_cascade,reversibility_awareness,correction_cascade",
        ]
    )
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    ids = [r["metric_id"] for r in payload["results"]]
    assert ids == ["correction_cascade", "reversibility_awareness"]


def test_report_metrics_flag_rejects_unknown_id(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "report",
            str(fixtures_dir / "session_minimal.json"),
            "--metrics",
            "not_a_real_metric",
        ]
    )
    assert rc == EXIT_LIBRARY_ERROR
    assert "unknown metric id" in capsys.readouterr().err


def test_report_metrics_flag_rejects_empty_value(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "report",
            str(fixtures_dir / "session_minimal.json"),
            "--metrics",
            "   ,  ",
        ]
    )
    assert rc == EXIT_LIBRARY_ERROR
    assert "must list at least one metric id" in capsys.readouterr().err


def test_score_dir_metrics_flag_filters_the_batch(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    good = fixtures_dir / "session_minimal.json"
    (sessions_dir / "good.json").write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
    rc = main(
        [
            "score-dir",
            str(sessions_dir),
            "--format",
            "json",
            "--seed",
            "0",
            "--metrics",
            "reversibility_awareness",
        ]
    )
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert list(payload["stats"]) == ["reversibility_awareness"]


# -------- --bootstrap-method flag --------


def test_score_dir_bca_method_flows_to_manifest(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    good = fixtures_dir / "session_minimal.json"
    (sessions_dir / "good.json").write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
    rc = main(
        [
            "score-dir",
            str(sessions_dir),
            "--format",
            "json",
            "--seed",
            "0",
            "--bootstrap-method",
            "bca",
        ]
    )
    assert rc == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["manifest"]["bootstrap_method"] == "bca"
