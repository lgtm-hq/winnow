"""What the command line shows of winnow's and its libraries' log output.

winnow logs through loguru and through the standard ``logging`` module. Left
alone, loguru prints every debug line on stderr. Only the root command calls
:func:`configure_logging`; importing winnow as a library configures nothing.
"""

from __future__ import annotations

import logging
import os
from contextlib import suppress
from dataclasses import dataclass
from typing import Final

import click
from loguru import logger

__all__ = ["configure_logging"]

_LOGURU_DEFAULT_SINK: Final = 0
_LOGURU_OFF: Final = frozenset({"0", "false", "no", "n", "nok", "off"})
"""The values of ``LOGURU_AUTOINIT`` that loguru reads as "no default sink"."""

_DEBUG_FORMAT: Final = "%(levelname)s | %(name)s - %(message)s"


class _CurrentStderr:
    """A stream that looks up ``sys.stderr`` each time it is written to."""

    def write(self, text: str) -> None:
        """Write text to the current standard error.

        Args:
            text: What to write.
        """
        click.echo(text, err=True, nl=False)


@dataclass
class _Installed:
    """What earlier calls of :func:`configure_logging` changed."""

    sink: int | None = None
    """The id of the loguru sink that was added."""

    root_level: int | None = None
    """The root logger's own level, while ``--debug`` replaces it."""


_STDERR: Final = _CurrentStderr()
_HANDLER: Final = logging.StreamHandler(_STDERR)
_INSTALLED: Final = _Installed()


def configure_logging(*, debug: bool) -> None:
    """Show warnings and errors on stderr, and debug output only when asked.

    Calling it again replaces what the previous call set up. Handlers that
    someone else added stay.

    Args:
        debug: Whether to show debug output too.
    """
    level = logging.DEBUG if debug else logging.WARNING
    _configure_loguru(level)
    _configure_standard_logging(level, debug=debug)


def _configure_loguru(level: int) -> None:
    """Replace loguru's default sink, or the previous call's, with one on stderr.

    Args:
        level: The lowest level to show.
    """
    sinks = [_INSTALLED.sink]
    if os.environ.get("LOGURU_AUTOINIT", "").lower() not in _LOGURU_OFF:
        # Without a default sink, its number belongs to someone else's.
        sinks.append(_LOGURU_DEFAULT_SINK)
    for sink in sinks:
        if sink is not None:
            with suppress(ValueError):  # already removed
                logger.remove(sink)
    _INSTALLED.sink = logger.add(_STDERR, level=level)


def _configure_standard_logging(level: int, *, debug: bool) -> None:
    """Show standard ``logging`` output on stderr.

    Args:
        level: The lowest level to show.
        debug: Whether loggers must let debug records through.
    """
    root = logging.getLogger()
    _HANDLER.setLevel(level)
    _HANDLER.setFormatter(logging.Formatter(_DEBUG_FORMAT if debug else None))
    root.addHandler(_HANDLER)  # does nothing when it is already there
    if debug and _INSTALLED.root_level is None:
        _INSTALLED.root_level = root.level
        root.setLevel(level)
    elif not debug and _INSTALLED.root_level is not None:
        root.setLevel(_INSTALLED.root_level)
        _INSTALLED.root_level = None
    # winnow reports itself what a failed EXIF read means.
    logging.getLogger("exifread").setLevel(logging.NOTSET if debug else logging.ERROR)
