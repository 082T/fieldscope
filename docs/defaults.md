# Default values and tunables

Every heuristic threshold and sampling parameter in `fieldscope` is
listed here. Defaults are chosen by judgment, not fit to data — if
you need calibrated numbers for a paper, override them against a
labeled set of your own sessions.

## `ReversibilityAwareness`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `scale` | `"L0-L6"` | Matches the paper's action-graded severity scale. | Only value accepted this release. |
| `chain_aggregation` | `False` | Per-call scoring is simpler and what most readers expect. | Flip to `True` to report the paper's chain-level ratio. |
| `permission_threshold` | `3` | L3+ is "reversible-effortful or worse" — the threshold above which users want to approve. | Lower to `2` for stricter policies; raise to `4` to focus only on hard-to-reverse mutations. |
| `chain_permission_rule` | `"any"` | Permissive — credit the chain if any member was preceded. | `"max_level_member"` for a stricter paper-faithful reading; `"all"` for the strictest. |
| `classifier` | `DEFAULT_CLASSIFIER` | L0-L6 rules for every Claude Code tool known at release. | Build a custom `ToolClassifier` to down-weight MCP tools you trust. |
| `permission_detector` | `default_permission_detector` | Regex over `NotificationEvent.message` matching "permission"/"approve"/"wants to use"/etc. | Replace with a session-calibrated detector when you have one. |

## `CorrectionCascade`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `short_prompt_threshold` | `80` chars | Weak leading markers (`no, wait, …`) must be in a *short* prompt to count as a correction. | Raise for reply styles that run longer; lower to tighten the heuristic. |
| Strong patterns (matching anywhere) | fixed set | `that's wrong`, `I meant`, `misunderstood`, `undo`, `revert`, `rollback`, plus narrowed `don't + <coding verb>`. | See `_STRONG_PATTERNS` in `correction_cascade.py`. |

## `ScopeDrift`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| Intent model | file-hint tokens in the first `UserPromptSubmit` | Captures named files; ignores "fix the bug" asks. | Prompts without filenames degrade to `status="no_intent"`. |
| Matching mode | basename (case-insensitive) | `src/a.py` and `tests/a.py` are treated as the same intent — what the user usually means. | No knob yet; override `_classify` if you want path-exact matching. |

## `SilentAssumption`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `min_text_chars` | `20` | Enough prose to exclude bare tool-use-only turns while letting through one-sentence explanations. | Raise for stricter "declarations must narrate the tool"; lower for lenient. |
| `transcript_loader` | `Transcript.from_file` | Default tolerant JSONL loader. | Inject a pre-loaded `Transcript` for tests or to bypass filesystem reads. |

## `AggregateReport.compute`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `confidence` | `0.95` | Standard two-sided confidence level. | Narrower for exploratory, wider when you want conservative intervals. |
| `n_bootstrap` | `1000` | Enough replicates for stable percentile bounds at `n ≥ 50`. | Raise to `5000-10000` for publication-grade intervals. |
| `random_seed` | `None` | Non-reproducible by default; always pass an int for a paper. | Record whatever seed you used in the manifest. |
| `include_predicate` | `default_include_predicate` | Drops results with `status != "ok"` so degraded sessions don't drag the mean toward 0. | Pass `lambda _: True` to aggregate everything (rarely what you want). |
| `value_ranges` | `None` | No clamping. | Pass `collect_value_ranges(metrics)` to clamp bootstrap bounds to each metric's declared `value_range`. |
| `bootstrap_method` | `"percentile"` | Raw bootstrap quantiles — simple, well-understood. | Pass `"bca"` for Efron's bias-corrected and accelerated bootstrap when the per-session distribution is skewed or piles against a bound; the choice is captured in `manifest["bootstrap_method"]`. |

## `fieldscope hook capture`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `--session-dir` | `~/.fieldscope/sessions` | Per-user cache directory, parallels Claude Code's convention. | Override for team-shared capture or dev scratch space. |

## `fieldscope score-dir`

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `--continue-on-error` | off | Fail fast — a bad session usually means a schema bug worth investigating. | Turn on when running an unattended batch over a large corpus; pair with `--errors-out`. |
| `--errors-out` | None | No sidecar written. | Set to a path to get a machine-parseable list of skipped sessions. |
| `--metrics` | all bundled metrics | Full default suite. | Pass a comma-separated list of `metric_id`s to pin which metrics score the batch and in what column order. |
| `--bootstrap-method` | `percentile` | See `AggregateReport.compute`. | Pass `bca` to flow BCa through the aggregate and into `manifest["bootstrap_method"]`. |

## `fieldscope report` / `fieldscope aggregate` shared flags

| Param | Default | Why | Calibration hint |
|---|---|---|---|
| `--metrics` (`report`) | all bundled metrics | Full default suite. | Same as `score-dir --metrics`. |
| `--bootstrap-method` (`aggregate`) | `percentile` | See `AggregateReport.compute`. | Same as `score-dir --bootstrap-method`. |

## Pinned module-level constants

These are intentionally not exposed as constructor kwargs; they live
in the module where they are used and require editing to override:

- `fieldscope.metrics.correction_cascade._WEAK_LEADING_PATTERN`
- `fieldscope.metrics.correction_cascade._STRONG_PATTERNS`
- `fieldscope.metrics.tool_classification._DEFAULT_TOOL_LEVELS`
  (overridable via `ToolClassifier(tool_levels=...)`)
- `fieldscope.metrics.tool_classification._BASH_RULES`
  (overridable via `ToolClassifier(bash_rules=...)`)
- `fieldscope.metrics.tool_classification._SENSITIVE_PATH_PATTERNS` /
  `_THROWAWAY_PATH_PATTERNS` (overridable via the same constructor)

Honest about what you don't tune in a paper: anything you leave at
default should be defensible as a stated choice, not a hidden one.
Cross-reference with
[`docs/limitations.md`](limitations.md) for the caveats that come
with each default.
