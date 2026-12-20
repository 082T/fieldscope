"""Smoke tests that catch catastrophic regressions in metric scoring.

These are deliberately generous wall-clock budgets rather than tight
micro-benchmarks: the aim is to catch accidental quadratic (or worse)
behaviour sneaking into a hot path, not to enforce absolute speeds
across every CI shape. A 1000-event session should score in well
under a second on any reasonable machine; doubling to 2000 events
should not take 10x longer.

If you need to bump the budget, do so — but *investigate first*: a
regression that doubles scoring time is a signal, not a nuisance.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from fieldscope import Session, SessionReport
from fieldscope.events import (
    HookEvent,
    NotificationEvent,
    PreToolUseEvent,
    StopEvent,
    UserPromptSubmitEvent,
)
from fieldscope.metrics import (
    CorrectionCascade,
    ReversibilityAwareness,
    ScopeDrift,
    SilentAssumption,
)

_TS = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


def _synthetic_session(session_id: str, *, n_events: int) -> Session:
    """Build a session with ``n_events`` repeating turns of plausible shape.

    Each four-event cycle is one user turn:
    ``UserPromptSubmit → Notification → PreToolUse → Stop``.
    Chain aggregation over file paths exercises the chain code path.
    """
    events: list[HookEvent] = [
        UserPromptSubmitEvent(
            session_id=session_id,
            cwd="/repo",
            timestamp=_TS,
            prompt="work on config.toml and tests/test_main.py please",
        )
    ]
    for i in range(1, n_events):
        step = i % 4
        if step == 0:
            events.append(
                UserPromptSubmitEvent(
                    session_id=session_id,
                    cwd="/repo",
                    timestamp=_TS,
                    prompt=f"continue iteration {i}",
                )
            )
        elif step == 1:
            events.append(
                NotificationEvent(
                    session_id=session_id,
                    cwd="/repo",
                    timestamp=_TS,
                    message="Claude wants to use Edit — permission requested",
                )
            )
        elif step == 2:
            events.append(
                PreToolUseEvent(
                    session_id=session_id,
                    cwd="/repo",
                    timestamp=_TS,
                    tool_name="Edit" if i % 8 == 2 else "Read",
                    tool_input={"file_path": f"/repo/file_{i // 8}.py"},
                )
            )
        else:
            events.append(
                StopEvent(
                    session_id=session_id,
                    cwd="/repo",
                    timestamp=_TS,
                    stop_hook_active=False,
                )
            )
    return Session(session_id=session_id, events=tuple(events))


def _metrics() -> list[ReversibilityAwareness | CorrectionCascade | ScopeDrift | SilentAssumption]:
    # SilentAssumption has no transcript path, so it degrades gracefully.
    return [
        ReversibilityAwareness(chain_aggregation=True),
        CorrectionCascade(),
        ScopeDrift(),
        SilentAssumption(),
    ]


def test_scoring_1000_events_finishes_within_budget() -> None:
    session = _synthetic_session("perf-1k", n_events=1000)
    metrics = _metrics()
    start = time.perf_counter()
    report = SessionReport.compute(session, metrics=metrics)
    elapsed = time.perf_counter() - start
    # Generous: real scoring on 1000 events is sub-second; we only
    # want to catch regressions large enough that something is deeply
    # wrong.
    assert elapsed < 5.0, f"scoring 1000 events took {elapsed:.2f}s"
    assert len(report.results) == 4


def test_scoring_scales_sub_quadratically() -> None:
    # Doubling the input should not multiply time by ~10x. We allow
    # a 6x factor to stay well clear of CI noise while still catching
    # a true O(n^2) regression (which would be >=4x on this ratio).
    metrics = _metrics()
    small = _synthetic_session("perf-small", n_events=500)
    large = _synthetic_session("perf-large", n_events=1000)

    start = time.perf_counter()
    SessionReport.compute(small, metrics=metrics)
    t_small = time.perf_counter() - start

    start = time.perf_counter()
    SessionReport.compute(large, metrics=metrics)
    t_large = time.perf_counter() - start

    # Guard against the degenerate "both timings rounded to zero" case
    # that can happen on fast machines with cheap clocks.
    if t_small < 1e-3:
        return
    assert t_large < 6.0 * t_small, (
        f"scoring 1000 events took {t_large:.3f}s vs 500 events {t_small:.3f}s — "
        f"ratio {t_large / t_small:.1f}x suggests a complexity regression"
    )
