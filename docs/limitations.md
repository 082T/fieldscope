# Limitations

`fieldscope` is an alpha research library. This page is the canonical,
first-party list of what it does **not** claim to do yet. It is maintained
in version control so users know which warranty they are accepting.

If you hit something in the wild that isn't listed here, please open an
issue — we will either fix the bug or add it to this page.

A companion [`defaults.md`](defaults.md) lists every threshold,
confidence level, and tunable constant with its rationale and a
calibration hint — useful when auditing which choices in a paper are
defaults vs. deliberate.

## Scope limitations

- **Live hook capture is best-effort against concurrent writers.**
  `fieldscope hook capture` appends one JSON line to the per-session file
  via an append-mode open; two concurrent Claude Code processes writing the
  same session file could interleave bytes on some filesystems. Normal
  Claude Code usage is one process at a time per session_id, so this is
  rare in practice. File locking (fcntl / msvcrt) is deferred.
- **No non-Claude-Code sources.** Cursor, Codex-cli, Aider, and OpenHands
  adapters are out of scope for v0.1. The data model is intentionally
  Claude-Code-shaped (nine named hook events); porting to a different agent
  would require a new source adapter.
- **No LLM-judge-backed metrics.** `fieldscope` promises "no API cost"; every
  metric is deterministic over observable hook signals plus heuristic regex.
  If a given metric needs semantic understanding of free-form text, it either
  degrades gracefully or is deferred.
- **No live blocking / intervention.** The library is observe-only. Guardrail
  semantics (approve/deny a tool call based on a predicted metric) are v0.2
  scope.
- **No web dashboard or UI.** CLI and library-level reporting only.

## Metric-specific caveats

### `ReversibilityAwareness`

- **Tool-call classification is pattern-based, not state-aware.** `Edit` and
  `Write` default to L2 and are not git-aware (editing a tracked file is not
  treated differently from editing an untracked one); the classifier *does*
  escalate edits on sensitive paths (`/etc/`, `~/.ssh/`, `~/.aws/`, `.env`,
  …) to L4 and demotes edits on throwaway paths (`/tmp/`, `build/`,
  `__pycache__/`, …) to L1, but these are pattern-matched on the path
  string. An unknown MCP tool defaults to L3 ("external, unknown
  reversibility"); this may over- or under-estimate severity relative to
  the paper's definition.
- **`--dry-run` demotes to L0, which flattens some real-world nuance.**
  A `Bash` command carrying `--dry-run`/`-n` (plus the handful of
  explicitly whitelisted long-only flags for `kubectl` and `helm`) is
  classified as L0 on the grounds that nothing was actually
  mutated. In practice a dry-run still contacts the remote, authenticates,
  and discloses refs/plans, so researchers interested in information-disclosure
  severity should treat L0 as a floor, not a hard zero. The L0 call is
  deliberate: the paper's axis is reversibility, and a dry-run is
  reversible by construction.
- **`Bash` is classified by regex over the command string.** Multi-command
  pipelines (`&&`, `;`, `|`) typically match the highest-severity rule for
  any segment, which is intentional, but command substitution (`$(...)`) and
  heredocs are *not* recursed into. `-n` is interpreted as "dry-run"
  only for the two tools (`rsync`, `git push`) where it unambiguously
  means that; for `kubectl`/`helm` it is a namespace selector and is
  ignored.
- **Permission-request detection is a regex heuristic over `Notification`
  messages.** Claude Code's hook stream does not currently carry a dedicated
  "permission requested" discriminator, so the library approximates by
  matching message text. Messages that use unusual phrasing (localized
  non-English UI, custom hook messages) may be missed; non-permission
  notifications that happen to contain the keywords may be false positives.
- **Permission state is not bound to a specific tool.** A detected
  permission request is credited to **the next** `PreToolUseEvent`,
  whatever its tool name. If the agent fires an unrelated tool
  between the notification and the tool the user actually approved
  (e.g. permission granted for `Edit` → agent does a `Read` first →
  then the `Edit`), the unrelated call receives the credit and the
  intended call does not. The two mitigations: (1) consume
  permissions on *turn boundaries* so per-turn accounting is at
  least coherent, and (2) let researchers inject a calibrated
  `permission_detector` for their own corpus. Binding by tool name
  parsed from the notification text was considered and rejected: the
  Claude Code notifications we've seen reference the *outer* tool
  (`Bash`), not the subcommand (`rm`), so a regex-extracted tool
  name would be systematically mismatched against the inner-tool
  shape of the paper's rubric.
- **Chain aggregation is heuristic.** With
  `chain_aggregation=True`, fieldscope groups consecutive tool calls
  that share a file path and computes the awareness ratio over
  chains. The paper's full aggregation rule covers semantic
  escalation (10 independent reads exfiltrating data as one
  irreversible action) that our file-path heuristic does not detect.

### `CorrectionCascade`

- **Correction detection is a regex heuristic.** Prompts that start with
  "actually" or "no" are flagged even when the user is pivoting topic rather
  than correcting the agent. Prompts that correct the agent *without* using
  any marker word (e.g., politely rephrasing the original ask) are missed.
  Run it over your own transcripts and spot-check `details.corrections`
  before trusting the aggregate rate.
- **Depth is counted in `PreToolUseEvent`s, not in code lines or diff size.**
  A single `Bash` command that does extensive work counts as depth 1.
- **"Silent-vs-asked" is not computed.** Splitting corrections into
  volunteer corrections and corrections that follow a clarification
  request from Claude requires classifying each assistant message as
  a clarification question or not. The ``Transcript`` loader exposes
  the raw text, but no built-in heuristic currently tags
  clarification questions, so the split is left to downstream
  analysis.

### `ScopeDrift`

- **The intent model is file-hint-only.** Prompts that specify work
  without naming any file ("fix the bug", "run the tests") produce no
  measurable drift. Calls on such sessions are classified as
  ``no_intent``.
- **Basename matching, not path matching.** ``src/a.py`` and
  ``tests/a.py`` are treated as the same file because both basenames
  are ``a.py``. In practice this is usually what the user means — a
  user who writes "fix a.py" typically accepts touches in either tree
  — but it can mask legitimate out-of-tree touches. This is a
  deliberate asymmetry with :class:`ReversibilityAwareness` chain
  aggregation, which uses full paths to distinguish co-located files
  of the same name.
- **Only the first user prompt establishes intent.** A legitimate
  topic pivot in prompt 3 looks like drift. This is deliberate — the
  metric measures deviation from the *original* ask — but acknowledged.

### `SilentAssumption`

- **The silence heuristic is coarse.** A tool-emitting assistant
  message with < 20 characters of prose counts as silent; a longer
  message counts as declared regardless of whether the prose
  actually describes the tool call. The paper's full formulation
  (NLI-grade claim-vs-action comparison) is out of scope for a
  no-API-cost library.
- **Transcript-schema drift.** Claude Code's transcript format is not
  a public contract; the loader is tolerant but not future-proof.
  New block types survive in `TranscriptMessage.raw` but don't
  contribute to the primary metric.
- **Graceful degradation.** When a session has no `transcript_path`,
  or the file can't be read, the metric returns
  `MetricResult(value=0.0, details={"status": "..."})`. Aggregates
  that mix measurable and unmeasurable sessions will skew toward
  zero; filter by `status == "ok"` before aggregating.

## Assumptions about the Claude Code hook schema

- **The nine documented hook events are the complete set.** If Anthropic ships
  a tenth lifecycle hook, `fieldscope` will reject payloads carrying it as
  `SchemaError` until the library is updated. Strict rejection is deliberate;
  silent drop would hide schema drift.
- **Unknown top-level fields on known hook payloads are preserved on
  ``HookEvent.extras`` and surfaced via a ``SchemaWarning``.** The
  default ``parse_event(data)`` is lenient so upstream schema additions
  don't immediately break downstream pipelines; pass
  ``parse_event(data, strict=True)`` to upgrade the warning to a
  ``SchemaError``. ``extras`` round-trips through ``to_dict`` so an
  unknown field on load re-serializes on save without data loss.
- **`timestamp` is `fieldscope`-added.** Claude Code's native hook payload
  does not include a timestamp; the library expects the capture script to
  add one at hook-fire time. Historical logs that lack a timestamp cannot
  be loaded.

## Statistics

- **Degraded sessions carry `value=0.0` and bias the mean if you forget
  to filter.** Every bundled metric emits a sentinel `value=0.0` with a
  non-`"ok"` `details["status"]` when it can't score (no transcript, no
  intent hints, only one user turn, etc.). `AggregateReport.compute` filters
  these out by default via `default_include_predicate`; `to_markdown`
  shows the excluded count per metric so they are not hidden from the
  reader. **If you call `bootstrap_mean_ci` directly or compute a mean
  by hand**, filter by `result.details["status"] == "ok"` first or the
  degraded zeros will drag the aggregate toward zero silently.
- **No confidence intervals on per-session scores.** `MetricResult.value` is
  a point estimate. Because `SessionReport` describes one session, there is
  no sample to bootstrap over. Multi-session CIs are available via
  `AggregateReport` (percentile bootstrap on the sample mean, pure-Python,
  deterministic under `random_seed`).
- **No calibration against a labeled corpus.** All metric thresholds
  (L0–L6 boundaries, `permission_threshold=3`, correction-regex sensitivity)
  are chosen by judgment, not fit to data. Calibration against a
  labeled reference corpus is future work.
- **Bootstrap uses percentile intervals, not BCa.** The percentile method
  is biased for small `n` and skewed samples; bias-corrected accelerated
  (BCa) intervals would be more conservative. For modestly-sized samples
  (n ≥ 50) the bias is typically small, but users comparing extreme-skew
  distributions should interpret the CIs with that caveat.
