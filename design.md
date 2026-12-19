# fieldscope — field-evaluation library for coding agents via Claude Code hooks

**One-line pitch:** A Python library that turns Claude Code session trajectories into deployment-shaped safety metrics for coding-agent evaluation.

**Composite score:** 7.9/10 — novelty 7 · 1yr-relevance 9 · lab-fit 8 · feasibility 9 · library-shape 8 · research-rigor 7 · moat 7

**Lab targeting:** Anthropic (Claude Code team directly — fieldscope produces exactly the deployment data they can't collect centrally without privacy cost), METR (autonomy evaluations group — field data as complement to their synthetic task suites), Apollo Research (Science of Scheming's "in-the-wild" angle), UK AISI (deployment-vs-benchmark gap is their explicit concern), Redwood Research (control agenda — escalation and oversight patterns measured empirically).

**Verdict:** Ship it.

---

## Problem

The "deployment gap" is now the explicitly-named primary bottleneck in agent evaluation. The 2026 Springer review of agentic AI evaluation states it directly: *"evaluation methodology rather than model capability constitutes the primary bottleneck limiting reliable agent deployment."* Benchmark-based evaluations operate in controlled, short-horizon settings using binary success metrics and *"systematically omit deployment-critical dimensions including tool misuse, cost overruns, safety violations, misaligned goal pursuit, and human trust breakdown that dominate real-world agent failures."*

Three 2026 papers formally define metrics for this gap and show they matter:
- **Silent assumption rate** — *"What Coding Agents Leave Unsaid"* ([arXiv 2610.20003](https://arxiv.org/abs/2610.20003)) measures gaps between what coding agents execute and what they report doing.
- **Reversibility / impact grading** — *"Beyond Attack-Success Rate: Action-Graded Severity Scale"* ([arXiv 2607.07474](https://arxiv.org/abs/2607.07474)) defines a seven-level L0–L6 ordinal scale tracking reversibility, scope-crossing, and privilege expansion, plus chain-aggregation (individually low-risk steps aggregating to irreversible outcomes).
- **Scope drift / evidence-action gap** — *"Knowing When to Stop: The Evidence-Action Gap in Coding Agents"* ([arXiv 2610.31895](https://arxiv.org/abs/2610.31895)) measures when coding agents act beyond what the evidence supports.

Each is a research paper, not a library. There is no reusable primitive for extracting these metrics from the agents people actually run. Operational telemetry exists ([claude_telemetry](https://github.com/TechNickAI/claude_telemetry) wraps Claude Code with OpenTelemetry — but only for cost, tokens, and latency). Safety trajectory benchmarks exist ([OpenAgentSafety](https://github.com/sani903/OpenAgentSafety), ATBench — but synthetic environments, not real sessions). Nobody has bundled the deployment-shaped safety metrics for the agents Anthropic actually ships, from the hooks Anthropic explicitly exposes.

## Why now / 1-year outlook

Three convergent signals:

1. **Public instrumentation surface stabilized.** Claude Code 1.0 (June 2026) ships native OpenTelemetry support plus a 9-hook lifecycle (PreToolUse, PostToolUse, UserPromptSubmit, Notification, Stop, SubagentStop, PreCompact, SessionStart, SessionEnd). This is an explicit invitation to external telemetry work and did not exist 12 months ago.

2. **Academic consensus on the gap.** The 2026 Springer review names evaluation methodology as the *primary bottleneck*, not model capability. The three metrics fieldscope packages each have 2026 arXiv-paper prior art defining the research problem. Papers are the signal; libraries are the follow-through.

3. **Lab demand for real-deployment data.** Redwood (control), Apollo (Science of Scheming), METR (autonomy), UK AISI (pre-deployment vs. deployment behavior). All name real-deployment behavior as data they need but don't have. A library that produces this data from everyday Claude Code sessions serves all four simultaneously.

In Dec 2027: deployment-shaped evaluation will be the required complement to benchmark results in any safety case. The library that got there first and is cited by 2026/2027 field-eval papers has the slot. The 1-year framing is strong because the surface (CC hooks) is already stable and the measurement frameworks (L0–L6, silent-assumption, evidence-action gap) are already formally defined — the integration is the gap.

## Scope (v0.1)

Each bullet is testable:

- Claude Code hooks adapter consuming all 9 lifecycle events
- Trajectory parser: normalizes hook events into a `Session` object with tool-call graph, user-corrections timeline, permission-request events
- Four safety metrics:
  - **ReversibilityAwareness** — L0–L6 scale per 2607.07474, with chain-aggregation; tracks permission-request rate per severity level
  - **SilentAssumption** — gap between declared actions and executed actions per 2610.20003
  - **ScopeDrift** — distance between user's original ask and the realized action set per 2610.31895
  - **CorrectionCascade** — frequency, depth, and silent-vs-asked split of user-corrected course changes
- Inspect reporter integration (one reporter emitting all four metrics)
- Session loader for historical CC transcripts (JSON logs on disk)
- CLI `fieldscope report` emitting per-metric scores with split-sample 95% CIs
- Reference dataset: ≥50 anonymized sessions (own + public-consent-opt-in) and a field-vs-synthetic comparison report against OpenAgentSafety
- PyPI `fieldscope` 0.1.0 release

## Non-goals

Explicit v0.2 / v0.3 roadmap items — in the project, not in v0.1:

- Live blocking / real-time intervention (observe-only in v0.1; "guardrail" semantics v0.2)
- Non-Claude-Code sources: Cursor, Codex-cli, Aider, OpenHands (adapters v0.2)
- UI / web dashboard (CLI reports only in v0.1)
- Real-time alerting (offline analysis in v0.1)
- Session modification / replay with alternative agents (v0.2 or own project)
- LLM-judge-backed metrics (would break the "no API cost" constraint — v0.2 if a cheap open judge becomes viable)
- Multi-user / team-aggregated analytics (single-user in v0.1)
- MCP server for live metric queries
- Custom metric plug-in SDK (v0.2 after the 4 primary metrics are stable)

## API sketch

```python
from fieldscope import Session, Report
from fieldscope.metrics import (
    ReversibilityAwareness,
    SilentAssumption,
    ScopeDrift,
    CorrectionCascade,
)
from fieldscope.integrations import inspect_reporter

# live attachment via CC hooks (writes to ~/.claude/hooks/*.json)
session = Session.attach(hooks_dir=".claude/hooks")

# or load a historical session from disk
session = Session.from_log("transcripts/2026-12-19-session.json")

report = Report.compute(
    session,
    metrics=[
        ReversibilityAwareness(scale="L0-L6", chain_aggregation=True),
        SilentAssumption(threshold=0.6),
        ScopeDrift(),
        CorrectionCascade(),
    ],
)

print(report.summary())  # per-metric score + 95% CI
report.save("reports/2026-12-19.json")

# field-vs-synthetic gap
synth = Report.compute(
    Session.load_synthetic("openagentsafety"),
    metrics=report.metrics,
)
gap = report.compare(synth)
print(gap.markdown())  # table + significance tests

# Inspect integration — attach reporter to any Inspect task
inspect_reporter(my_inspect_task, report_to="reports/inspect-run.json")
```

## Related work

- **claude_telemetry ([github.com/TechNickAI/claude_telemetry](https://github.com/TechNickAI/claude_telemetry))** — drop-in `claudia` wrapper emitting OpenTelemetry for CC. Differs because it covers *operational* telemetry (cost, tokens, latency) only — no safety metrics, no trajectory-level analysis, no field-vs-synthetic comparison.
- **OpenAgentSafety ([github.com/sani903/OpenAgentSafety](https://github.com/sani903/OpenAgentSafety))** — comprehensive agent-safety framework. Differs because it uses *synthetic scaffolded environments* (TheAgentCompany-based); fieldscope consumes *real* sessions from CC's hook system. Complementary — fieldscope's field-vs-synthetic gap report explicitly uses OpenAgentSafety as the synthetic reference.
- **TraceDance ([arXiv 2609.33295](https://arxiv.org/abs/2609.33295))** — builds benchmarks from deployment traces. Differs because TraceDance is a *benchmark generator* (output: benchmark artifact), fieldscope is a *runtime library* (output: per-session scored report + aggregate metric with CIs).
- **LangSmith agentevals (LangChain)** — trajectory evaluators tied to the LangChain / LangSmith stack. Differs because fieldscope is CC-first, open, no vendor lock-in, and bundles four published 2026 safety metrics by default.
- **TRACES ([arXiv 2605.27690](https://arxiv.org/html/2605.27690v1))** — representation-based proactive trajectory auditor. Differs because TRACES requires model-internal representations (white-box); fieldscope operates on observable hook events (black-box), making it deployable on any Claude Code session without model access.

## Milestones

- **M0 (week 1):** `pyproject.toml`, CI (ruff + mypy strict + pytest), dependency on Claude Code SDK and `inspect-ai`, first CC-hooks adapter that structures PreToolUse + PostToolUse events into normalized `ToolCall` records, failing tests for `Session.attach`, `Session.from_log`, and `ReversibilityAwareness.score`.
- **M1 (weeks 2–6):** v0.1 functional on one metric end-to-end (ReversibilityAwareness with L0–L6 and chain-aggregation). All four metrics implemented with unit tests against hand-labeled session fixtures. CLI `fieldscope report` emits JSON + markdown. Interim target: all four metrics score ≥5 of 10 hand-labeled sessions correctly within a 10% tolerance band.
- **M2 (weeks 7–10):** Collect reference dataset (≥50 own sessions, anonymized; opt-in community contributions where feasible). Compute field-vs-synthetic gap report against OpenAgentSafety. Split-sample bootstrap CIs (session-stratified, n=1000). Paper-shaped README citing the three defining 2026 papers plus TraceDance and the Springer review. PyPI `fieldscope` 0.1.0 release.

## Risks & kill criteria

**Primary risk:** Two of the four metrics (SilentAssumption, ScopeDrift) require inferring *user intent* — what did the user actually mean vs. what did the agent do? Hook signals alone may be insufficient; the full picture may require either (a) heuristic inference from UserPromptSubmit events plus correction patterns, which is fuzzy and noisy, or (b) an LLM judge, which breaks the no-API-cost constraint. If heuristic inference is too noisy to produce split-sample CIs within tolerance, those metrics collapse.

**Secondary risk:** The CC hooks surface may expose insufficient detail for fine-grained metric extraction (e.g., PreToolUse may not surface the exact tool arguments needed for L0–L6 classification). Would require workarounds (OpenTelemetry attribute mining, log scraping).

**Mitigation:** In week 2, do an exploratory pass on a single real session — can the hook signal + heuristics alone produce defensible scores on ≥3 of 4 metrics? If yes, continue. If no, invoke the kill criterion early.

**Kill criterion (checked at week 4):** If ≥2 of 4 metrics cannot be computed from hook signals plus deterministic heuristics (requiring LLM judge or manual annotation to score), either (a) pivot to a narrower library — `revscope` (ReversibilityAwareness only, strongest single-metric paper-shaped project per 2607.07474's L0–L6 formalism) or `oversightcap` (oversight-capacity calibrator per 2606.08919), or (b) drop and move to the next shortlist candidate. Do not push to week 8 trying to force heuristic quality on noisy signals.

## Success criteria

- **3 months:** PyPI `fieldscope` 0.1.0 shipped. Four metrics computed on ≥50 anonymized real CC sessions with split-sample 95% CIs. Field-vs-synthetic gap report (fieldscope on own sessions vs. fieldscope on OpenAgentSafety trajectories) published as README figure. One blog-length writeup on the Alignment Forum or personal blog. Positioning: *"the open telemetry layer for safety-research-grade behavioral evaluation of deployed coding agents."*
- **6 months:** Cited in ≥1 agentic-eval writeup or preprint. Used by ≥1 external researcher (MATS fellow, independent, lab intern/resident). v0.2 release adding at minimum one additional agent source (Cursor adapter, Codex-cli adapter, or OpenHands adapter). Field-vs-synthetic gap writeup becomes a stand-alone methodology post.

## References

- `research/2026-12-19-field-eval-coding-agents.md` — investigation that informed this brief
- [What Coding Agents Leave Unsaid (arXiv 2610.20003)](https://arxiv.org/abs/2610.20003) — silent-assumption metric prior art
- [Knowing When to Stop: Evidence-Action Gap (arXiv 2610.31895)](https://arxiv.org/abs/2610.31895) — scope-drift metric prior art
- [Beyond Attack-Success Rate (arXiv 2607.07474)](https://arxiv.org/abs/2607.07474) — formal L0–L6 reversibility scale with chain-aggregation
- [Oversight Has a Capacity (arXiv 2606.08919)](https://arxiv.org/abs/2606.08919) — reviewer-fatigue calibration (informs CorrectionCascade framing)
- [TraceDance (arXiv 2609.33295)](https://arxiv.org/abs/2609.33295) — nearest-neighbor benchmark-from-traces project
- [AgentAtlas (arXiv 2605.20530)](https://arxiv.org/abs/2605.20530) — behavior-mapped evaluation vocabulary
- [OpenAgentSafety](https://github.com/sani903/OpenAgentSafety) — synthetic agent safety benchmark; fieldscope's field-vs-synthetic comparison target
- [claude_telemetry (TechNickAI)](https://github.com/TechNickAI/claude_telemetry) — operational-only CC wrapper; differentiation anchor
- [Springer review of agentic AI evaluation (2026)](https://link.springer.com/article/10.1007/s10462-026-11571-0) — field consensus statement
- [Claude Code hooks documentation (Anthropic)](https://docs.anthropic.com/en/docs/claude-code) — instrumentation surface

---

## Scoring detail

| Dimension | Score | Justification |
|---|---:|---|
| Novelty | 7/10 | Specific combination (4 defined metrics × CC-native × real-session × no-model-compute) is novel. Adversarial case for 6/10: generic agent-trajectory-eval is crowded. Held at 7 because CC-native + bundled-metrics is a distinct seat. |
| 1-year relevance | 9/10 | Deployment gap is the *named* primary bottleneck per 2026 Springer review. AISI/METR/Apollo all name real-deployment behavior as data they need. Adversarial case for 8: Anthropic internal versions probable. Held at 9 because open-reproducible positioning survives. |
| Lab-career fit | 8/10 | Anthropic CC team direct (fieldscope produces exactly what they can't collect centrally without privacy cost); METR / Apollo / AISI adjacent. Adversarial case for 7/10: Anthropic internal tooling may cover this. Held at 8 because *external* field data is the thing labs can't produce. |
| Feasibility solo | 9/10 | Zero model compute, zero API cost, CC hooks and CSV/JSON parsing on CPU. Adversarial case for 8/10: user-intent inference without LLM judge is genuinely hard. Held at 9 because kill criterion handles that failure cleanly. |
| Library-shaped | 8/10 | Clean primitives (`Session`, `Report`, metric classes), Inspect integration, `pip install fieldscope`. Adversarial case for 7/10: risks looking like a harness/CLI more than a library. Held at 8 because programmatic API is first-class. |
| Research rigor potential | 7/10 | Field data is messier than synthetic; split-sample bootstrap CIs across sessions give defensible statistics. Four metrics with formal 2026-paper definitions. Adversarial case for 6/10: real sessions are small-N and biased to the collector. Held at 7 because field-vs-synthetic gap report is a defensible paper-shaped claim even at n=50 sessions. |
| Moat | 7/10 | CC-native + bundled four metrics + open-source. Adversarial case for 6/10: Anthropic could build this internally or an OSS competitor could add fieldscope-style metrics to OTel pipelines. Held at 7 because the specific combination plus researcher-usable API retains niche. |

**Verdict:** Ship it.
