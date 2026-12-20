# fieldscope examples

Self-contained scripts that demonstrate one feature each. Every
example is executed by the test suite (``tests/unit/test_examples.py``)
so they cannot bitrot.

Run any of them against the shipped fixtures:

```bash
python examples/score_session.py
python examples/aggregate_sessions.py
python examples/custom_metric.py
python examples/end_to_end.py
```

- [score_session.py](score_session.py) — load one session log,
  compute all four bundled metrics, print markdown.
- [aggregate_sessions.py](aggregate_sessions.py) — compute reports
  across the fixture directory and print an aggregate with bootstrap
  CIs.
- [custom_metric.py](custom_metric.py) — ten-line example of writing
  and plugging in your own :class:`Metric` subclass.
- [end_to_end.py](end_to_end.py) — the full capture-to-paper pipeline:
  every session in a directory scored with all four bundled metrics,
  per-session reports persisted, an aggregate report with bootstrap
  CIs clamped to each metric's declared ``value_range``, and a
  reproducibility manifest printed alongside the markdown table.
