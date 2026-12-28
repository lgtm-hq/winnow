"""Tests for what the command line lets through from the logging libraries."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import click
import pytest
from assertpy import assert_that
from click.testing import CliRunner
from loguru import logger

from tests.script_runner import run_script
from winnow.cli import main

_RUN_CLI = "from winnow.cli import main; main()"
_FIXTURES = Path(__file__).parent.parent / "media" / "fixtures"


@pytest.fixture(autouse=True)
def quiet_afterwards() -> Iterator[None]:
    """Leave the process as a command without ``--debug`` does.

    Yields:
        To the test.
    """
    yield
    CliRunner().invoke(main, [])


@pytest.fixture
def chatty_command() -> Iterator[str]:
    """Register a throwaway command that logs through both libraries.

    Yields:
        The registered command name; it is removed again on teardown.
    """
    name = "chatty"

    @click.command(name=name)
    def chatty() -> None:
        """Log one debug line and one warning through each library."""
        logger.debug("loguru detail")
        logger.warning("loguru warning")
        logging.getLogger("winnow.chatty").debug("standard detail")
        logging.getLogger("winnow.chatty").warning("standard warning")
        logging.getLogger("exifread").warning("exifread warning")
        click.echo("result")

    main.add_command(chatty)
    yield name
    main.commands.pop(name)


def _run_cli(*args: str, cwd: Path) -> tuple[str, str]:
    """Run winnow in a fresh interpreter, where no test has touched logging.

    Args:
        *args: Command-line arguments.
        cwd: Working directory.

    Returns:
        What it wrote to stdout and to stderr.
    """
    result = run_script(
        [sys.executable, "-c", _RUN_CLI, *args],
        env=os.environ,
        cwd=cwd,
        timeout=60,
        check=True,
    )
    return result.stdout, result.stderr


def test_info_on_unreadable_image_prints_no_debug_lines(tmp_path: Path) -> None:
    """An image nothing can read is reported on stdout alone."""
    (tmp_path / "empty.jpg").touch()

    stdout, stderr = _run_cli("info", "empty.jpg", cwd=tmp_path)

    assert_that(stdout).contains("empty.jpg")
    assert_that(stderr).is_empty()


def test_live_photos_prints_no_debug_lines(tmp_path: Path) -> None:
    """A folder with a damaged image is scanned without debug lines."""
    _, stderr = _run_cli("live-photos", str(_FIXTURES), cwd=tmp_path)

    assert_that(stderr).is_empty()


def test_debug_option_shows_debug_lines(chatty_command: str) -> None:
    """``--debug`` adds both libraries' detail on stderr and leaves stdout alone."""
    quiet = CliRunner().invoke(main, [chatty_command])
    debug = CliRunner().invoke(main, ["--debug", chatty_command])

    assert_that(quiet.stderr).contains("loguru warning", "standard warning")
    assert_that(quiet.stderr).does_not_contain("detail", "exifread warning")
    assert_that(debug.stderr).contains(
        "loguru detail",
        "standard detail",
        "exifread warning",
    )
    assert_that(debug.stdout).is_equal_to(quiet.stdout).is_equal_to("result\n")


def test_other_handlers_survive(chatty_command: str) -> None:
    """Handlers and the root level that someone else set stay as they were."""
    lines: list[str] = []
    handler = logging.NullHandler()
    root = logging.getLogger()
    root.addHandler(handler)
    level = root.level
    sink = logger.add(lines.append, level="DEBUG", format="{message}")
    try:
        CliRunner().invoke(main, ["--debug", chatty_command])
        CliRunner().invoke(main, [chatty_command])

        assert_that(root.handlers).contains(handler)
        assert_that(root.level).is_equal_to(level)
        assert_that(lines).is_equal_to(["loguru detail\n", "loguru warning\n"] * 2)
    finally:
        logger.remove(sink)
        root.removeHandler(handler)


def test_unknown_config_key_still_warns(tmp_path: Path) -> None:
    """winnow's own warning about a configuration file is printed once."""
    config = tmp_path / "winnow.yaml"
    config.write_text("unknown_key: 1\n", encoding="utf-8")

    result = CliRunner().invoke(main, ["config", "validate", "--config", str(config)])

    assert_that(result.stderr.count("unknown_key")).is_equal_to(1)
    assert_that(result.stdout).does_not_contain("unknown_key")


@pytest.mark.parametrize("root_args", [[], ["--debug"]], ids=["quiet", "debug"])
def test_repeated_commands_do_not_duplicate_handlers(
    monkeypatch: pytest.MonkeyPatch,
    chatty_command: str,
    root_args: list[str],
) -> None:
    """Each command of an interactive session prints its warnings once.

    ``--debug`` on the session holds for every command in it.
    """
    monkeypatch.setattr("winnow.cli.repl.stdin_is_interactive", lambda: True)

    result = CliRunner().invoke(
        main,
        root_args,
        input=f"{chatty_command}\n" * 3 + "exit\n",
    )

    details = 3 if root_args else 0
    assert_that(result.stdout.count("result")).is_equal_to(3)
    for library in ("loguru", "standard"):
        assert_that(result.stderr.count(f"{library} warning")).is_equal_to(3)
        assert_that(result.stderr.count(f"{library} detail")).is_equal_to(details)


def test_debug_inside_a_session_holds_for_one_command(
    monkeypatch: pytest.MonkeyPatch,
    chatty_command: str,
) -> None:
    """``--debug`` typed in the interactive mode does not stick."""
    monkeypatch.setattr("winnow.cli.repl.stdin_is_interactive", lambda: True)

    result = CliRunner().invoke(
        main,
        [],
        input=f"--debug {chatty_command}\n{chatty_command}\nexit\n",
    )

    assert_that(result.stderr.count("loguru detail")).is_equal_to(1)
    assert_that(result.stderr.count("standard detail")).is_equal_to(1)


def test_import_leaves_logging_alone(tmp_path: Path) -> None:
    """Importing winnow, its command line included, configures no logging."""
    code = """
import logging
root = logging.getLogger()
before = (list(root.handlers), root.level, logging.getLogger("exifread").level)
import winnow, winnow.media, winnow.cli
after = (list(root.handlers), root.level, logging.getLogger("exifread").level)
print(before == after)
from loguru import logger
logger.debug("through the default handler")
logger.remove(0)
logger.error("through any other handler")
"""
    result = run_script(
        [sys.executable, "-c", code],
        env=os.environ | {"LOGURU_AUTOINIT": "true"},
        cwd=tmp_path,
        timeout=60,
        check=True,
    )

    assert_that(result.stdout).is_equal_to("True\n")
    assert_that(result.stderr.count("through the default handler")).is_equal_to(1)
    assert_that(result.stderr).does_not_contain("through any other handler")


def test_first_sink_survives_without_a_default_sink(tmp_path: Path) -> None:
    """With loguru's default sink switched off, sink 0 is the caller's own."""
    code = """
from click.testing import CliRunner
from loguru import logger
from winnow.cli import main
sink = logger.add(lambda line: print(line, end=""), format="{message}")
CliRunner().invoke(main, [])
CliRunner().invoke(main, [])
logger.error(f"sink {sink} is alive")
"""
    result = run_script(
        [sys.executable, "-c", code],
        env=os.environ | {"LOGURU_AUTOINIT": "False"},
        cwd=tmp_path,
        timeout=60,
        check=True,
    )

    assert_that(result.stdout).is_equal_to("sink 0 is alive\n")
