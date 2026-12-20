# Contributing to fieldscope

Thanks for considering a contribution. `fieldscope` is an alpha
research library, so the workflow is lightweight — one maintainer,
one branch (`main`), small focused PRs.

## Dev setup

```bash
git clone https://github.com/082T/fieldscope
cd fieldscope
python -m pip install -e ".[dev]"
pre-commit install
```

Python 3.11+ is required.

## The gauntlet

Every PR must pass all four checks locally and in CI:

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pytest
```

Coverage is enforced at 85% branch; current library coverage sits in
the mid-90s. If your change drops coverage below the floor, add tests.

## Where things live

```
src/fieldscope/
    events.py                 # typed CC hook event dataclasses
    session.py                # Session container (JSON + JSONL)
    transcript.py             # tolerant loader for CC assistant transcripts
    report.py                 # SessionReport
    aggregate.py              # AggregateReport + bootstrap CIs
    cli.py                    # fieldscope CLI entry points
    exceptions.py             # FieldscopeError hierarchy + SchemaWarning
    _bootstrap.py             # pure-Python percentile bootstrap
    _io.py                    # atomic write helper
    _version.py               # single source of truth for __version__
    metrics/
        base.py               # Metric ABC + MetricResult
        tool_classification.py   # L0-L6 ToolClassifier (public; injectable)
        _text_analysis.py     # shared file-hint extraction
        reversibility.py      # ReversibilityAwareness (L0-L6)
        correction_cascade.py # CorrectionCascade
        scope_drift.py        # ScopeDrift
        silent_assumption.py  # SilentAssumption (transcript-backed)
tests/
    unit/                     # example-based tests
    property/                 # Hypothesis property tests
    fixtures/                 # synthetic session JSON logs
examples/                     # runnable scripts, executed by the test suite
docs/limitations.md           # first-party inventory of what we don't do yet
```

## Adding a metric

1. New file under `src/fieldscope/metrics/<metric_id>.py`.
2. Subclass `fieldscope.metrics.base.Metric`:
   - Set `metric_id: ClassVar[str]` to a stable snake_case identifier.
   - Implement `def score(self, session: Session) -> MetricResult`.
3. Re-export from `src/fieldscope/metrics/__init__.py`.
4. Add unit tests under `tests/unit/test_<metric_id>.py` covering:
   - metric ID stability
   - empty-session behavior
   - every explicit branch in your scorer
   - at least one fixture-file integration test
5. Document any heuristic assumptions in `docs/limitations.md`.

## Style

- NumPy docstrings on every public symbol. `Parameters` / `Returns` /
  `Raises` / `Examples` sections.
- One required method per ABC. Keep extension points small.
- Raise from `fieldscope.exceptions.FieldscopeError` subclasses for
  library-logic errors (bad session shape, schema drift, unreadable
  files). Constructor-time parameter validation may raise `ValueError`
  per standard Python idiom; reserve `RuntimeError` for truly
  unrecoverable state (prefer a `FieldscopeError` subclass instead).
- Fail loudly at system boundaries (file I/O, user input); trust
  internal callers.
- No comments explaining *what* code does; only *why* when non-obvious.

## Commits & PRs

- Keep PRs small — one feature or one bug fix per PR.
- Reference the relevant arXiv paper in the commit message when
  adding or changing a metric.
- Don't bump the version in PRs; the maintainer tags releases.
