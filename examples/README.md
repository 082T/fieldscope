# fieldscope examples

Self-contained scripts that demonstrate one feature each. Every
example is executed by the test suite (``tests/unit/test_examples.py``)
so they cannot bitrot.

Run any of them against the shipped fixtures:

```bash
python examples/score_session.py
python examples/aggregate_sessions.py
python examples/custom_metric.py
```

- [score_session.py](score_session.py) — load one session log,
  compute the bundled metrics, print markdown.
- [aggregate_sessions.py](aggregate_sessions.py) — compute reports
  across the fixture directory and print an aggregate with bootstrap
  CIs.
- [custom_metric.py](custom_metric.py) — ten-line example of writing
  and plugging in your own :class:`Metric` subclass.
