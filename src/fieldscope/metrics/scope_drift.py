"""ScopeDrift metric — distance between the user's original ask and realized actions.

Operationalizes the evidence-action gap framing of arXiv:2610.31895
with the signals :mod:`fieldscope` actually has: the first
``UserPromptSubmit`` in the session (the *ask*) and the ``tool_input``
of every subsequent ``PreToolUse`` event (the *realization*).

How the heuristic works
-----------------------
The scorer extracts **file hints** from the user's original prompt —
tokens that look like filenames (``parser.py``, ``README.md``,
``./src/foo.ts``). For each tool call, it extracts file paths from
the ``tool_input`` dict's string values using the same regex, then
compares basenames (case-insensitive).

Each call is classified as one of four states:

- ``in_scope`` — at least one of the call's files matches an intent
  file hint.
- ``out_of_scope`` — the call touches a file, but none of them match
  intent hints.
- ``no_action_files`` — the call's ``tool_input`` contains no
  file-shaped strings (e.g. ``git status`` via ``Bash``). Excluded
  from the drift denominator.
- ``no_intent`` — the original prompt contained no file hints. All
  calls fall here; the metric degrades to a score of ``0.0`` because
  drift is not measurable.

The primary :attr:`MetricResult.value` is the fraction of
**measurable** calls (those where both intent and action produced
file hints) that fell out of scope. Range ``[0, 1]``; higher is
worse.

Details payload
---------------
Two different ``status`` fields appear in the result:

- Top-level ``details["status"]`` — ``"ok"`` when at least one
  measurable call was scored, ``"no_intent"`` when the first user
  prompt carried no file hints, ``"no_measurable_calls"`` when
  tool calls carried no file paths at all.
- Per-call ``details["annotations"][i]["status"]`` — one of
  ``"in_scope"``, ``"out_of_scope"``, ``"no_action_files"``,
  ``"no_intent"``, describing how that specific call was classified.

Known limitations
-----------------
- Only file-shaped tokens contribute to the intent model. "Fix the
  bug" with no filename never produces measurable drift.
- Only the *first* ``UserPromptSubmit`` establishes intent; later
  topic pivots will show as drift. This is deliberate — the metric
  measures deviation from the *original* ask.
- Basename matching is exact (case-insensitive). ``a.py`` and
  ``b/a.py`` match; ``apy.py`` and ``a.py`` do not.
"""

from __future__ import annotations

from typing import ClassVar, Final

from fieldscope.events import PreToolUseEvent, UserPromptSubmitEvent
from fieldscope.metrics._text_analysis import (
    extract_action_files,
    extract_file_hints_from_text,
)
from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.session import Session

_STATUS_IN_SCOPE: Final[str] = "in_scope"
_STATUS_OUT_OF_SCOPE: Final[str] = "out_of_scope"
_STATUS_NO_ACTION_FILES: Final[str] = "no_action_files"
_STATUS_NO_INTENT: Final[str] = "no_intent"


class ScopeDrift(Metric):
    """Fraction of measurable tool calls that drift outside the original scope.

    Examples
    --------
    >>> from fieldscope.metrics import ScopeDrift
    >>> ScopeDrift.metric_id
    'scope_drift'
    """

    metric_id: ClassVar[str] = "scope_drift"
    value_range: ClassVar[tuple[float, float] | None] = (0.0, 1.0)

    def score(self, session: Session) -> MetricResult:
        """Score ``session`` and return the scope-drift rate.

        Parameters
        ----------
        session : Session
            The session to score.

        Returns
        -------
        MetricResult
            ``value`` is the fraction of measurable tool calls that
            touched files not referenced by the first user prompt.
            ``0.0`` when no drift is measurable (missing intent hints,
            missing action files, or zero tool calls).
        """
        intent_hints: set[str] = set()
        intent_seen = False
        total_calls = 0
        measurable_calls = 0
        in_scope_calls = 0
        out_of_scope_calls = 0
        annotations: list[dict[str, object]] = []

        for event in session:
            if isinstance(event, UserPromptSubmitEvent):
                if not intent_seen:
                    intent_hints = extract_file_hints_from_text(event.prompt)
                    intent_seen = True
                continue
            if isinstance(event, PreToolUseEvent):
                total_calls += 1
                action_files = extract_action_files(event.tool_input)
                status = self._classify(intent_hints, action_files)
                if status == _STATUS_IN_SCOPE:
                    measurable_calls += 1
                    in_scope_calls += 1
                elif status == _STATUS_OUT_OF_SCOPE:
                    measurable_calls += 1
                    out_of_scope_calls += 1
                annotations.append(
                    {
                        "tool_name": event.tool_name,
                        "status": status,
                        "action_files": sorted(action_files),
                        "timestamp": event.timestamp.isoformat(),
                    }
                )

        scope_drift_rate = out_of_scope_calls / measurable_calls if measurable_calls else 0.0
        if not intent_seen or not intent_hints:
            status = "no_intent"
        elif measurable_calls == 0:
            status = "no_measurable_calls"
        else:
            status = "ok"

        return MetricResult(
            metric_id=self.metric_id,
            value=scope_drift_rate,
            details={
                "status": status,
                "intent_file_hints": sorted(intent_hints),
                "total_calls": total_calls,
                "measurable_calls": measurable_calls,
                "in_scope_calls": in_scope_calls,
                "out_of_scope_calls": out_of_scope_calls,
                "scope_drift_rate": scope_drift_rate,
                "annotations": annotations,
            },
        )

    @staticmethod
    def _classify(intent_hints: set[str], action_files: set[str]) -> str:
        if not intent_hints:
            return _STATUS_NO_INTENT
        if not action_files:
            return _STATUS_NO_ACTION_FILES
        if intent_hints & action_files:
            return _STATUS_IN_SCOPE
        return _STATUS_OUT_OF_SCOPE


__all__ = ["ScopeDrift"]
