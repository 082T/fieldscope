"""Smoke-test the shipped examples/ scripts so they can't bitrot."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, cast

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent.parent / "examples"


def _load_example(name: str) -> Any:
    path = EXAMPLES_DIR / f"{name}.py"
    assert path.exists(), f"Example {name}.py not found"
    spec = importlib.util.spec_from_file_location(f"examples_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_score_session_example_runs_and_prints_report(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_example("score_session")
    rc = cast(int, module.main([]))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Session report" in out
    assert "reversibility_awareness" in out


def test_aggregate_sessions_example_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_example("aggregate_sessions")
    rc = cast(int, module.main([]))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Aggregate report" in out


def test_custom_metric_example_runs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_example("custom_metric")
    rc = cast(int, module.main([]))
    assert rc == 0
    out = capsys.readouterr().out
    assert "unique_tool_count" in out


def test_end_to_end_example_runs(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    module = _load_example("end_to_end")
    rc = cast(int, module.main([str(EXAMPLES_DIR.parent / "tests" / "fixtures"), str(tmp_path)]))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Aggregate report" in out
    assert "Reproducibility manifest" in out
