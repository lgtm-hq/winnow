"""Settings for the command-line tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep output from wrapping inside the path of a temporary folder.

    How long that path is depends on the machine and on parallel runs.
    """
    monkeypatch.setenv("COLUMNS", "300")
