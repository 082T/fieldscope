"""Correction-cascade metric — frequency and depth of user-corrected turns.

Framed by the Oversight-Has-a-Capacity analysis (arXiv:2606.08919): a
coding agent that forces the user into frequent course corrections is
drawing on a bounded oversight budget. :mod:`fieldscope` operationalizes
this as the fraction of user turns (after the first) that read as
corrections of the agent's prior turn.

How corrections are detected
----------------------------
The hook stream carries ``UserPromptSubmitEvent`` for every user
message but does not label which are initial asks, which are
follow-ups, and which are corrections. :mod:`fieldscope` applies a
regex heuristic over the prompt text with two tiers:

- **Weak leading markers** that count only when the prompt opens
  with the word followed by punctuation *and* the prompt is short
  enough to read as a direct response (``no``, ``wait``, ``stop``,
  ``actually``, ``nope``).
- **Strong patterns** matched anywhere in the prompt: explicit
  disagreement (``that's wrong``, ``not what I meant``, ``you
  misunderstood``), undo verbs (``undo``, ``revert``, ``rollback``),
  and the narrowed ``don't + <coding-agent verb>`` family
  (``delete``, ``touch``, ``modify``, ``change``, ``run``,
  ``remove``, ``execute``, ``edit``, ``write``, ``push``,
  ``commit``, ``create``, ``install``).

The heuristic is intentionally conservative — false positives (a
user genuinely pivoting with "actually, let me think...") are
acknowledged in ``docs/limitations.md`` and the per-correction
breakdown in ``details`` lets callers filter further.

Depth
-----
For each detected correction, "depth" is the number of
``PreToolUseEvent`` records that fired in the preceding turn (i.e.
the actions the user is now correcting). High depth means the agent
went far before hearing the course correction.

Details payload
---------------
- ``status : str`` — ``"ok"`` when two or more user turns were seen,
  ``"single_turn"`` otherwise (unmeasurable)
- ``user_turn_count : int``
- ``correction_count : int``
- ``correction_rate : float`` — the primary :attr:`MetricResult.value`
- ``mean_depth : float`` — ``0.0`` when no corrections occurred
- ``max_depth : int``
- ``corrections : list[dict]`` — per-correction ``prompt``, ``depth``,
  ``timestamp``
"""

from __future__ import annotations

import re
from typing import ClassVar, Final

from fieldscope.events import PreToolUseEvent, UserPromptSubmitEvent
from fieldscope.metrics.base import Metric, MetricResult
from fieldscope.session import Session

_STRONG_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bthat'?s\s+(wrong|not\s+right|not\s+what)", re.IGNORECASE),
    re.compile(r"\bi\s+(meant|said|wanted|asked\s+for)\b", re.IGNORECASE),
    re.compile(r"\byou\s+(shouldn'?t|should\s+not|misunderstood)", re.IGNORECASE),
    re.compile(r"\b(undo|revert|rollback)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+what\s+i\b", re.IGNORECASE),
    # "don't + verb" is restricted to concrete coding-agent verbs.
    # Generic verbs like `do`/`try`/`use`/`apply`/`call`/`add` are
    # excluded because they are heavily overloaded in natural English
    # ("don't try again later", "don't use the GPU", "don't add
    # insult to injury") and produce noisy false positives.
    re.compile(
        r"\bdon'?t\s+(delete|touch|modify|change|run|remove|execute|"
        r"edit|write|push|commit|create|install)\b",
        re.IGNORECASE,
    ),
)

# Weak leading markers only count as a correction when they are
# immediately followed by punctuation (``no, that's wrong`` → yes;
# ``no worries`` → no) AND the whole prompt is short enough to read as
# a direct response rather than a topic pivot.
_WEAK_LEADING_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^\s*(no|wait|stop|actually|nope)\b\s*[,:;.!?]",
    re.IGNORECASE,
)
_DEFAULT_SHORT_PROMPT_THRESHOLD: Final[int] = 80


def _is_correction(prompt: str, *, short_prompt_threshold: int) -> bool:
    """Return ``True`` when the prompt matches a correction heuristic."""
    text = prompt.strip()
    for pattern in _STRONG_PATTERNS:
        if pattern.search(text):
            return True
    return bool(_WEAK_LEADING_PATTERN.search(text) and len(text) <= short_prompt_threshold)


class CorrectionCascade(Metric):
    """Fraction of user turns that correct the agent's prior work.

    Parameters
    ----------
    short_prompt_threshold : int, optional
        Maximum character length for the weak leading-marker rule (a
        prompt opening with ``no,``/``wait,``/``stop,``/``actually,``/
        ``nope,`` counts as a correction only when the full stripped
        text is at most this long). Defaults to ``80`` — enough to
        catch typical course-correction one-liners while rejecting
        topic pivots. Raise this for reply styles that run longer;
        lower it to tighten the heuristic.

    Examples
    --------
    >>> from fieldscope.metrics import CorrectionCascade
    >>> metric = CorrectionCascade()
    >>> metric.metric_id
    'correction_cascade'
    """

    metric_id: ClassVar[str] = "correction_cascade"
    value_range: ClassVar[tuple[float, float] | None] = (0.0, 1.0)

    def __init__(
        self,
        *,
        short_prompt_threshold: int = _DEFAULT_SHORT_PROMPT_THRESHOLD,
    ) -> None:
        if short_prompt_threshold < 0:
            raise ValueError(f"short_prompt_threshold must be >= 0, got {short_prompt_threshold}.")
        self.short_prompt_threshold = short_prompt_threshold

    def score(self, session: Session) -> MetricResult:
        """Score ``session`` and return the correction rate.

        Parameters
        ----------
        session : Session
            The session to score.

        Returns
        -------
        MetricResult
            ``value`` is the correction rate in ``[0, 1]`` (higher is
            worse). ``0.0`` when the session has at most one user turn
            or no corrections.
        """
        user_turn_count = 0
        correction_count = 0
        total_depth = 0
        max_depth = 0
        corrections: list[dict[str, object]] = []
        current_turn_tool_calls = 0
        seen_first_prompt = False

        for event in session:
            if isinstance(event, UserPromptSubmitEvent):
                user_turn_count += 1
                if seen_first_prompt and _is_correction(
                    event.prompt, short_prompt_threshold=self.short_prompt_threshold
                ):
                    depth = current_turn_tool_calls
                    correction_count += 1
                    total_depth += depth
                    max_depth = max(max_depth, depth)
                    corrections.append(
                        {
                            "prompt": event.prompt,
                            "depth": depth,
                            "timestamp": event.timestamp.isoformat(),
                        }
                    )
                seen_first_prompt = True
                current_turn_tool_calls = 0
                continue
            if isinstance(event, PreToolUseEvent):
                current_turn_tool_calls += 1

        correction_rate = correction_count / (user_turn_count - 1) if user_turn_count > 1 else 0.0
        mean_depth = total_depth / correction_count if correction_count else 0.0
        status = "ok" if user_turn_count > 1 else "single_turn"

        return MetricResult(
            metric_id=self.metric_id,
            value=correction_rate,
            details={
                "status": status,
                "user_turn_count": user_turn_count,
                "correction_count": correction_count,
                "correction_rate": correction_rate,
                "mean_depth": mean_depth,
                "max_depth": max_depth,
                "short_prompt_threshold": self.short_prompt_threshold,
                "corrections": corrections,
            },
        )


__all__ = ["CorrectionCascade"]
