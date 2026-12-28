"""Settings for the whole test suite."""

from __future__ import annotations

from collections.abc import Generator
from typing import Final, Protocol

import pytest

_CRASHES: Final = pytest.StashKey[list[str]]()


class _Controller(Protocol):
    """The part of pytest-xdist's untyped controller that is used here."""

    config: pytest.Config


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: _Controller, error: object | None) -> None:
    """Note that a parallel test process died.

    pytest-xdist replaces such a process, and fails the run only when a test was
    running in it. One that dies while it loads or ends would go unnoticed.

    Args:
        node: The pytest-xdist controller of the process.
        error: What went wrong, or ``None`` after a normal end.
    """
    if error:
        node.config.stash.setdefault(_CRASHES, []).append(str(error))


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_sessionfinish(session: pytest.Session) -> Generator[None]:
    """Fail a run in which a test process died, even if every test passed.

    It runs first, so that report plugins write the exit code it sets.

    Args:
        session: The session that ends.

    Yields:
        To the other plugins, once the exit code is right.
    """
    if session.config.stash.get(_CRASHES, []) and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    yield


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter,
    config: pytest.Config,
) -> None:
    """Say why the run failed.

    Args:
        terminalreporter: Where to write.
        config: The configuration of the run.
    """
    for crash in config.stash.get(_CRASHES, []):
        terminalreporter.write_line(f"ERROR: a test process died: {crash}", red=True)
