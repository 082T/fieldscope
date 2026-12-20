"""SilentAssumption metric — gap between declared and executed actions.

Operationalizes "What Coding Agents Leave Unsaid"
(arXiv:2610.20003) with a conservative heuristic: assistant messages
that fire tool calls but carry **no narration** are counted as silent.
Primary :attr:`MetricResult.value` is the fraction of tool-emitting
assistant messages that fall below a configurable text-length
threshold. Range ``[0, 1]``; higher is worse.

Why heuristic
-------------
The paper's full formulation diffs the agent's natural-language claims
against its realized actions, which requires per-tool-use intent
extraction (an NLI-grade task). :mod:`fieldscope` approximates this
with two signals, both pure-stdlib:

- **silent_rate** (the primary ``value``) — fraction of assistant
  messages carrying tool uses but fewer than ``min_text_chars``
  characters of prose. A message that invokes ``Edit`` with no
  explanation reads as silent.
- **declaration_rate** (in ``details``) — fraction of **distinct
  tool names per assistant message** whose name appears in the
  enclosing message's text, summed across messages. Deduplicating
  per message prevents three ``Edit`` invocations in one message
  with a single "edit" mention from counting as 3/3 instead of
  1/1. The raw invocation count is available as
  ``total_tool_invocations``.

Degradation
-----------
When the session has no ``transcript_path``, the scorer returns a
``MetricResult`` with ``value=0.0`` and ``details["status"]`` set to
``"no_transcript"`` (or similar). Callers checking the status field
can filter unmeasurable sessions out of aggregates rather than
silently averaging a zero.

See Also
--------
fieldscope.transcript.Transcript : the loader used under the hood.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import PurePath
from typing import ClassVar

from fieldscope.exceptions import FieldscopeError
from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.session import Session
from fieldscope.transcript import Transcript


def _redact_transcript_path(path: str) -> str:
    """Return a safe identifier for an attacker-controlled transcript path.

    Session JSON is treated as untrusted by :mod:`fieldscope`'s threat
    model (see ``SECURITY.md``). An attacker who controls ``transcript_path``
    could point it at a sensitive location; echoing the resolved path
    back in :class:`MetricResult` details would leak that choice to
    anyone the report is shared with. Rendering the basename only is
    enough to disambiguate per-session transcripts in normal use while
    denying the attacker an echo-back channel.
    """
    name = PurePath(path.replace("\\", "/")).name
    return name or "<transcript>"


TranscriptLoader = Callable[[str], Transcript]


class SilentAssumption(Metric):
    """Fraction of tool-emitting assistant messages that carry no narration.

    Parameters
    ----------
    min_text_chars : int, optional
        Messages whose stripped text is strictly shorter than this
        threshold count as silent. Defaults to ``20`` — enough to
        exclude bare tool-use-only turns while letting through
        one-sentence explanations.
    transcript_loader : Callable[[str], Transcript], optional
        Injection point for custom transcript sources (e.g. a
        pre-loaded :class:`Transcript`). Defaults to
        :meth:`Transcript.from_file`.
    """

    metric_id: ClassVar[str] = "silent_assumption"
    value_range: ClassVar[tuple[float, float] | None] = (0.0, 1.0)

    def __init__(
        self,
        *,
        min_text_chars: int = 20,
        transcript_loader: TranscriptLoader | None = None,
    ) -> None:
        if min_text_chars < 0:
            raise ValueError(f"min_text_chars must be >= 0, got {min_text_chars}.")
        self.min_text_chars = min_text_chars
        self._loader: TranscriptLoader = transcript_loader or Transcript.from_file

    def score(self, session: Session) -> MetricResult:
        """Score ``session`` and return the silent-assumption rate."""
        transcript_paths = {event.transcript_path for event in session if event.transcript_path}
        if not transcript_paths:
            return self._degraded(
                status="no_transcript",
                reason="session has no transcript_path on any event",
            )
        if len(transcript_paths) > 1:
            return self._degraded(
                status="multiple_transcripts",
                reason=(
                    f"session references {len(transcript_paths)} distinct "
                    f"transcript paths; fieldscope v0.1 does not aggregate "
                    f"across them"
                ),
            )
        transcript_path = next(iter(transcript_paths))
        try:
            transcript = self._loader(transcript_path)
        except FieldscopeError as exc:
            # Do NOT echo the attacker-controlled path in the reason
            # string — the result payload may be shared downstream and
            # we don't want to leak which paths fieldscope tried to
            # dereference. The redacted basename is enough to debug
            # a benign misconfiguration.
            return self._degraded(
                status="transcript_unreadable",
                reason=(
                    f"failed to load transcript {_redact_transcript_path(transcript_path)!r}: "
                    f"{type(exc).__name__}"
                ),
            )

        return self._score_transcript(transcript)

    def _score_transcript(self, transcript: Transcript) -> MetricResult:
        assistant_messages_with_tools = 0
        silent_messages = 0
        total_tool_invocations = 0
        total_distinct_tools = 0
        declared_distinct_tools = 0
        per_message: list[dict[str, object]] = []

        for message in transcript.assistant_messages():
            if not message.tool_uses:
                continue
            assistant_messages_with_tools += 1
            text = message.text_content.strip()
            text_lower = text.lower()
            is_silent = len(text) < self.min_text_chars
            if is_silent:
                silent_messages += 1
            # Count distinct tool names per message so a message that
            # fires three Edits with a single "edit" mention in text
            # contributes (1 declared) / (1 distinct tool) instead of
            # the over-credited 3/3 the naive implementation produced.
            # The raw invocation count stays available as
            # ``num_tool_invocations`` and ``total_tool_invocations`` —
            # distinct from ``total_distinct_tools`` (the denominator
            # of ``declaration_rate``) to prevent miscalculation.
            unique_names: set[str] = set()
            for tool_use in message.tool_uses:
                total_tool_invocations += 1
                raw_name = tool_use.get("name")
                tool_name = raw_name if isinstance(raw_name, str) else ""
                if tool_name:
                    unique_names.add(tool_name)
            declared_names = [name for name in sorted(unique_names) if name.lower() in text_lower]
            total_distinct_tools += len(unique_names)
            declared_distinct_tools += len(declared_names)
            per_message.append(
                {
                    "text_chars": len(text),
                    "num_tool_invocations": len(message.tool_uses),
                    "num_distinct_tools": len(unique_names),
                    "is_silent": is_silent,
                    "declared_tool_names": declared_names,
                }
            )

        silent_rate = (
            silent_messages / assistant_messages_with_tools
            if assistant_messages_with_tools
            else 0.0
        )
        declaration_rate = (
            declared_distinct_tools / total_distinct_tools if total_distinct_tools else 0.0
        )

        return MetricResult(
            metric_id=self.metric_id,
            value=silent_rate,
            details={
                "status": "ok",
                "transcript_source": _redact_transcript_path(transcript.source_path),
                "assistant_messages_with_tools": assistant_messages_with_tools,
                "silent_messages": silent_messages,
                "silent_rate": silent_rate,
                "total_tool_invocations": total_tool_invocations,
                "total_distinct_tools": total_distinct_tools,
                "declared_distinct_tools": declared_distinct_tools,
                "declaration_rate": declaration_rate,
                "min_text_chars_threshold": self.min_text_chars,
                "per_message": per_message,
            },
        )

    def _degraded(self, *, status: str, reason: str) -> MetricResult:
        """Return a zero-valued result with a diagnostic ``status`` key set.

        Carries every key the ``ok`` payload carries (with
        empty/zero values where the transcript was never loaded),
        plus a ``reason`` key describing why the metric degraded.
        Downstream consumers can read the common keys without
        branching on ``status`` and inspect ``reason`` separately
        when they need it.
        """
        return MetricResult(
            metric_id=self.metric_id,
            value=0.0,
            details={
                "status": status,
                "reason": reason,
                "transcript_source": "",
                "assistant_messages_with_tools": 0,
                "silent_messages": 0,
                "silent_rate": 0.0,
                "total_tool_invocations": 0,
                "total_distinct_tools": 0,
                "declared_distinct_tools": 0,
                "declaration_rate": 0.0,
                "min_text_chars_threshold": self.min_text_chars,
                "per_message": [],
            },
        )


__all__ = ["SilentAssumption"]
