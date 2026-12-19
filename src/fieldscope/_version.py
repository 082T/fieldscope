"""Single source of truth for the package version.

The build backend reads :pydata:`__version__` from this module (configured via
``[tool.hatch.version]`` in ``pyproject.toml``). The public ``__version__``
attribute re-exported from :mod:`fieldscope` must always agree with the
distribution version on PyPI and the git tag of the release commit.
"""

from __future__ import annotations

__version__ = "0.1.0"
