"""Settings for the whole test suite."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol
from uuid import uuid4

import pytest

if TYPE_CHECKING:
    from tests.relationship_support import GeneratedCases

_CRASHES: Final = pytest.StashKey[list[str]]()
_PICTURES: Final = pytest.StashKey[Path]()
"""Where the processes of this run share generated pictures. No other run knows the
name, and the folder exists only once a test asked for it."""

_FORMATS: Final = ("heic", "webp")
"""Optional formats; a case that needs one is marked ``needs_<format>``."""

_FORMAT_RAN: Final[dict[str, bool]] = {}
"""The formats that a finished test needed, and whether such a test really ran."""


class _Controller(Protocol):
    """The part of pytest-xdist's untyped controller that is used here."""

    config: pytest.Config
    workerinput: dict[str, object]


def skipped_formats(environ: Mapping[str, str], ran: Mapping[str, bool]) -> list[str]:
    """Name the formats that a run had to cover and skipped everywhere.

    Required are the formats in ``WINNOW_REQUIRE_FORMATS``, and in GitHub Actions all
    of them. A run without any test for a format is not a full run, and may pass.

    Args:
        environ: The environment of the run.
        ran: The formats that tests needed, and whether such a test really ran.

    Returns:
        The names in order.

    Raises:
        pytest.UsageError: If the variable names an unknown format.
    """
    listed = environ.get("WINNOW_REQUIRE_FORMATS", "").split(",")
    required = {name.strip().lower() for name in listed} - {""}
    if unknown := required.difference(_FORMATS):
        raise pytest.UsageError(f"WINNOW_REQUIRE_FORMATS: unknown {sorted(unknown)}")
    if environ.get("GITHUB_ACTIONS") == "true":
        required.update(_FORMATS)
    return sorted(name for name in required if ran.get(name) is False)


def _missing(config: pytest.Config) -> list[str]:
    """Apply :func:`skipped_formats` in the main process, which gets every report."""
    if hasattr(config, "workerinput"):
        return []
    return skipped_formats(os.environ, _FORMAT_RAN)


def pytest_configure(config: pytest.Config) -> None:
    """Name the shared folder, register the markers and check the variable.

    Args:
        config: The configuration of the run.
    """
    given = getattr(config, "workerinput", {}).get("pictures")
    fresh = Path(tempfile.gettempdir()) / f"winnow-pictures-{uuid4().hex}"
    config.stash[_PICTURES] = Path(given) if given else fresh
    for name in _FORMATS:
        config.addinivalue_line("markers", f"needs_{name}: writes a {name} file")
    skipped_formats(os.environ, {})


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: _Controller) -> None:
    """Tell a parallel process where the shared folder is.

    Args:
        node: The pytest-xdist controller of the process.
    """
    node.workerinput["pictures"] = str(node.config.stash[_PICTURES])


def pytest_unconfigure(config: pytest.Config) -> None:
    """Delete the shared folder once every parallel process has ended.

    Args:
        config: The configuration of the run.
    """
    if not hasattr(config, "workerinput"):
        shutil.rmtree(config.stash[_PICTURES], ignore_errors=True)


@pytest.fixture(scope="session")
def relationship_cases(pytestconfig: pytest.Config) -> GeneratedCases:
    """Generate the copies of #406 once for all parallel processes.

    Args:
        pytestconfig: Holds the folder that they share.

    Returns:
        The manifest and the pictures, which are only to be read.
    """
    from tests.relationship_support import shared_cases

    return shared_cases(pytestconfig.stash[_PICTURES])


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
    """Fail a run that lost a test process or skipped a required format everywhere.

    It runs first, so that report plugins write the exit code it sets.

    Args:
        session: The session that ends.

    Yields:
        To the other plugins, once the exit code is right.
    """
    failed = session.config.stash.get(_CRASHES, []) or _missing(session.config)
    if failed and session.exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    yield


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Note whether a test that needs a format ran or was skipped.

    Args:
        report: The report of one phase of a test.
    """
    if report.when != "call" and not report.skipped:
        return
    for name in _FORMATS:
        if f"needs_{name}" in report.keywords:
            _FORMAT_RAN[name] = _FORMAT_RAN.get(name, False) or not report.skipped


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
    for name in _missing(config):
        text = f"ERROR: every {name} test was skipped, but this run requires {name}"
        terminalreporter.write_line(text, red=True)
