# fieldscope

**Field-evaluation metrics for coding agents, derived from Claude Code hooks.**

[![PyPI version](https://img.shields.io/pypi/v/fieldscope.svg)](https://pypi.org/project/fieldscope/)
[![Python versions](https://img.shields.io/pypi/pyversions/fieldscope.svg)](https://pypi.org/project/fieldscope/)
[![CI](https://github.com/082T/fieldscope/actions/workflows/ci.yml/badge.svg)](https://github.com/082T/fieldscope/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)](docs/limitations.md)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-blue.svg)](pyproject.toml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25451177.svg)](https://doi.org/10.5281/zenodo.25451177)

`fieldscope` consumes the Claude Code hook event stream from real coding sessions
and produces *deployment-shaped* safety metrics that synthetic eval benchmarks
cannot capture — reversibility-awareness ratio, correction-cascade rate,
scope-drift rate, and silent-assumption rate.

> **Status:** alpha (0.1.x). The public API (everything in `__all__`) may
> change between minor versions. See [`docs/limitations.md`](docs/limitations.md)
> for the complete list of what the library currently does *not* do.

## Install

```bash
pip install fieldscope
# or
uv add fieldscope
```

Requires Python 3.11+.

### Install the in-development tip

While `fieldscope` is alpha the `main` branch gets improvements between
PyPI releases. To pick those up:

```bash
pip install git+https://github.com/082T/fieldscope.git
# or to pin to a specific commit:
pip install git+https://github.com/082T/fieldscope.git@<commit-sha>
```

Published releases on PyPI remain the citation target (every tag is
archived on Zenodo with a DOI — see [Citation](#citation)).

## Quickstart

Score a saved Claude Code session log with the bundled metrics:

```python
from fieldscope import AggregateReport, Session, SessionReport
from fieldscope.metrics import (
    CorrectionCascade,
    ReversibilityAwareness,
    collect_value_ranges,
)

metrics = [ReversibilityAwareness(), CorrectionCascade()]
session = Session.from_log("transcripts/2026-12-19-session.json")
report = SessionReport.compute(session, metrics=metrics)
print(report.to_markdown())
report.save("reports/2026-12-19-session.json")

# Many sessions → bootstrap confidence intervals, clamped to each
# metric's declared value_range so boundary-piled samples don't leak
# past [0, 1].
agg = AggregateReport.compute(
    [report, ...],
    random_seed=0,
    value_ranges=collect_value_ranges(metrics),
)
print(agg.to_markdown())
```

Or from the command line:

```bash
fieldscope report transcripts/2026-12-19-session.json
fieldscope report transcripts/2026-12-19-session.json --format json
fieldscope score-dir sessions/ --reports-dir reports/ --aggregate aggregate.json --seed 0
fieldscope aggregate reports/ --seed 0

# Score only a subset of metrics (comma-separated metric_ids).
fieldscope report session.json --metrics reversibility_awareness,correction_cascade

# Request Efron's bias-corrected and accelerated bootstrap CIs — recommended
# when the per-session value distribution is skewed or piles against a bound.
fieldscope aggregate reports/ --seed 0 --bootstrap-method bca
```

## Capturing live Claude Code sessions

Wire `fieldscope hook capture` into Claude Code's hooks config
(`~/.claude/settings.json`) and every session Claude Code runs will be
written to `~/.fieldscope/sessions/<session_id>.jsonl` for later
scoring:

```json
{
  "hooks": {
    "PreToolUse":        [{"matcher": "", "hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "PostToolUse":       [{"matcher": "", "hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "UserPromptSubmit":  [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "Notification":      [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "Stop":              [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "SubagentStop":      [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "PreCompact":        [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "SessionStart":      [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}],
    "SessionEnd":        [{"hooks": [{"type": "command", "command": "fieldscope hook capture"}]}]
  }
}
```

Then score afterwards with:

```bash
fieldscope report ~/.fieldscope/sessions/<session_id>.jsonl
```

(Or load programmatically via `Session.load(path)` — picks the right
JSON vs JSONL loader by suffix.)

## Paper workflow — capture to table in four commands

```bash
# 1. Wire fieldscope hook capture into ~/.claude/settings.json (see above),
#    run Claude Code normally for the duration of your study.

# 2. Score every captured session; save per-session reports + the aggregate.
fieldscope score-dir ~/.fieldscope/sessions \
    --reports-dir ./reports \
    --aggregate ./aggregate.json \
    --seed 0 \
    --continue-on-error \
    --errors-out ./skipped.json

# 3. Render the aggregate as a markdown table ready to paste into LaTeX.
fieldscope aggregate ./reports --format markdown --seed 0

# 4. (Optional) inspect the reproducibility manifest embedded in the aggregate.
python -c "import json; print(json.load(open('aggregate.json'))['manifest'])"
```

The `aggregate.json` carries a `manifest` block (fieldscope version,
Python/platform, classifier-rule SHA-256, input session IDs) so a
reader can confirm that a cited number was produced by the exact code
and inputs you cite. The `examples/end_to_end.py` script does the
equivalent programmatically.

## Why this exists

The 2026 Springer review of agentic-AI evaluation names it directly:
*"evaluation methodology rather than model capability constitutes the primary
bottleneck limiting reliable agent deployment."* Benchmark-based evaluations
run in controlled, short-horizon settings with binary success metrics and
*"systematically omit deployment-critical dimensions including tool misuse,
cost overruns, safety violations, misaligned goal pursuit, and human trust
breakdown that dominate real-world agent failures."*

Three 2026 papers formally define metrics for this gap — reversibility
awareness ([2607.07474](https://arxiv.org/abs/2607.07474)), silent-assumption
rate ([2610.20003](https://arxiv.org/abs/2610.20003)), scope drift
([2610.31895](https://arxiv.org/abs/2610.31895)) — and show they matter.
Each is a research paper, not a library. `fieldscope` is the reusable primitive
that extracts these metrics from the agents people actually run, using the
hook lifecycle Claude Code 1.0 explicitly exposes.

## Features

- **Nine typed hook-event dataclasses** covering every Claude Code lifecycle
  event (`PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Notification`,
  `Stop`, `SubagentStop`, `PreCompact`, `SessionStart`, `SessionEnd`).
  Lenient by default — unknown fields are preserved on `HookEvent.extras`
  and surface a `SchemaWarning`; pass `parse_event(data, strict=True)` to
  reject them instead. Round-trip via `to_dict` / `parse_event`.
- **`Session` container** with atomic `save` / `from_log` JSON round-trip and
  schema-version guarding.
- **`ReversibilityAwareness` metric** per
  [2607.07474](https://arxiv.org/abs/2607.07474): classifies every tool call
  on the L0–L6 action-graded severity scale, detects permission-request
  `Notification`s heuristically, and reports the paper's awareness ratio.
- **`CorrectionCascade` metric** per the oversight-capacity framing of
  [2606.08919](https://arxiv.org/abs/2606.08919): regex heuristics over
  `UserPromptSubmit` prompts detect course-correction turns and measure their
  depth in tool calls.
- **`ScopeDrift` metric** per the evidence-action gap of
  [2610.31895](https://arxiv.org/abs/2610.31895): extracts file-hint tokens
  from the user's original ask and flags tool calls that touch files
  outside that scope.
- **`SilentAssumption` metric** per
  [2610.20003](https://arxiv.org/abs/2610.20003): consumes the Claude
  Code assistant transcript (via the tolerant `Transcript` loader) and
  flags tool-emitting assistant messages that carry no narration.
- **`SessionReport`** composes any set of metrics, round-trips to JSON, and
  renders a compact markdown summary.
- **`AggregateReport`** composes many per-session reports into per-metric
  summaries with bootstrap CIs — raw percentile by default, Efron's
  bias-corrected and accelerated (BCa) on request — clamped to each
  metric's declared `value_range`. The chosen method is recorded in
  the aggregate's reproducibility `manifest`.
- **Four-command CLI**: `fieldscope report <session>` scores one session
  (markdown or JSON); `fieldscope score-dir <dir>` scores every session
  under a directory and optionally writes per-session reports and the
  aggregate; `fieldscope aggregate <reports-dir>` aggregates already-saved
  per-session reports; `fieldscope hook capture` reads one Claude Code
  hook payload on stdin and appends it to the per-session JSONL file for
  later scoring.

## Calibrating the L0-L6 classifier

`ReversibilityAwareness` uses a `ToolClassifier` whose rule tables you
can swap without monkey-patching. Derive a classifier with
`dataclasses.replace` so the fields you don't override keep their
defaults:

```python
import dataclasses

from fieldscope.metrics import (
    DEFAULT_CLASSIFIER,
    L1_REVERSIBLE_AUTOMATIC,
    ReversibilityAwareness,
    ToolClassifier,
)

# Down-weight a trusted MCP tool and tighten a sensitive path.
calibrated = dataclasses.replace(
    DEFAULT_CLASSIFIER,
    tool_levels={
        **DEFAULT_CLASSIFIER.tool_levels,
        "mcp__trusted__query": (L1_REVERSIBLE_AUTOMATIC, "trusted read-only MCP"),
    },
)
metric = ReversibilityAwareness(classifier=calibrated)
```

`ToolClassifier` is a `frozen=True, slots=True` dataclass. Every rule
table (`tool_levels`, `bash_rules`, `sensitive_path_patterns`,
`throwaway_path_patterns`, `edit_tools`) is a constructor argument,
and `AggregateReport`'s manifest records a SHA-256 of the classifier
tables so a paper reader can detect when the numbers were produced
with a non-default classifier.

## Calibrating thresholds against your own corpus

Every default threshold in `fieldscope` is a stated judgment, not a
fit to labelled data (see [`docs/defaults.md`](docs/defaults.md) for
the full table). If you plan to cite fieldscope numbers, validate
the defaults against your own sessions first. The canonical shape of
a calibration run is:

```python
from fieldscope import AggregateReport, Session, SessionReport
from fieldscope.metrics import ReversibilityAwareness, collect_value_ranges

sessions = [Session.load(p) for p in sorted(corpus_dir.glob("*.json"))]
for threshold in (2, 3, 4):
    metric = ReversibilityAwareness(permission_threshold=threshold)
    reports = [SessionReport.compute(s, metrics=[metric]) for s in sessions]
    agg = AggregateReport.compute(
        reports,
        random_seed=0,
        bootstrap_method="bca",
        value_ranges=collect_value_ranges([metric]),
    )
    print(threshold, agg.get("reversibility_awareness").mean)
```

Then pick the threshold whose aggregate behaviour matches your human
judgment on a small held-out subset — fieldscope is deliberately
open about every knob so this sweep is a few lines, not a fork.

## Advanced usage

Extending with a custom metric is ten lines — subclass `Metric`, set
`metric_id`, implement `score`:

```python
from fieldscope import Metric, MetricResult, Session
from fieldscope.events import PreToolUseEvent


class ToolCallCount(Metric):
    metric_id = "tool_call_count"

    def score(self, session: Session) -> MetricResult:
        n = sum(1 for e in session if isinstance(e, PreToolUseEvent))
        return MetricResult(metric_id=self.metric_id, value=float(n))
```

What `fieldscope` does *not* do yet — heuristic trade-offs, known
blind spots, and statistical caveats — is in
[`docs/limitations.md`](docs/limitations.md).

## Defaults and tunables

Every threshold, confidence level, and heuristic constant is listed
in [`docs/defaults.md`](docs/defaults.md) with its rationale and a
calibration hint. Anything you leave at default should be defensible
as a stated choice, not a hidden one.

## Known limitations

See [`docs/limitations.md`](docs/limitations.md) — a first-party, non-
exhaustive list of what `fieldscope` does *not* claim to do yet, maintained
in version control so users know what warranty they're accepting.

Highlights:
- `ReversibilityAwareness` tool-call classification is heuristic (not
  git-state-aware); `rm -rf` is L5 regardless of whether `/tmp/foo` matters.
- Permission-request detection relies on regex over `Notification` messages
  rather than a dedicated hook discriminator, which does not exist yet.
- The Claude Code transcript format is not a public contract — expect
  schema drift across CC versions. The loader is deliberately tolerant.
- Chain aggregation for `ReversibilityAwareness` is heuristic
  (file-path overlap). See [`docs/limitations.md`](docs/limitations.md).
- `AggregateReport` ships with bootstrap CIs — raw percentile by
  default, Efron BCa on request — clamped to each metric's declared
  `value_range`. Calibration against a labeled ≥50-session reference
  corpus is a separate research milestone, not a library primitive.

## Related work

- **[claude_telemetry](https://github.com/TechNickAI/claude_telemetry)** —
  drop-in wrapper emitting OpenTelemetry from Claude Code. Differs because
  it covers *operational* telemetry (cost, tokens, latency) only — no
  safety metrics, no trajectory-level analysis, no field-vs-synthetic
  comparison.
- **[OpenAgentSafety](https://github.com/sani903/OpenAgentSafety)** — synthetic
  agent-safety framework. Differs because it uses scaffolded synthetic
  environments; `fieldscope` consumes real sessions from Claude Code's
  hook system. Complementary — `fieldscope`'s planned field-vs-synthetic
  gap report uses OpenAgentSafety as the synthetic reference.
- **[LangSmith agentevals](https://github.com/langchain-ai/agentevals)** —
  trajectory evaluators tied to the LangChain / LangSmith stack. Differs
  because `fieldscope` is Claude-Code-first, open, no vendor lock-in, and
  bundles published 2026 safety metrics by default.
- **[TRACES (arXiv:2605.27690)](https://arxiv.org/abs/2605.27690)** —
  representation-based proactive trajectory auditor. Differs because it
  requires model-internal representations (white-box); `fieldscope`
  operates on observable hook events (black-box).

## Citation

If you use `fieldscope` in research, please cite it via the metadata in
[`CITATION.cff`](CITATION.cff):

```bibtex
@software{torbarina_fieldscope_2026,
  author    = {Torbarina, Roko},
  title     = {fieldscope: field-evaluation metrics for coding agents via Claude Code hooks},
  year      = {2026},
  version   = {0.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25451178},
  url       = {https://doi.org/10.5281/zenodo.25451178},
  license   = {MIT},
}
```

The DOI above pins to v0.2.0. Use the concept DOI
[10.5281/zenodo.25451177](https://doi.org/10.5281/zenodo.25451177) when
you want to cite "whatever the latest archived version is."

## License

MIT — see [`LICENSE`](LICENSE).
