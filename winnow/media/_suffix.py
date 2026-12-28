"""One rule for a file name's extension, the same on every Python version."""

from __future__ import annotations


def name_suffix(name: str) -> str:
    """Return a file name's extension.

    ``PurePath.suffix`` changed in Python 3.14: before it, ``"..mkv"`` ends in
    ``".mkv"`` and ``"name."`` in ``""``; from it on, they end in ``""`` and
    ``"."``. Here leading dots never start an extension, as in ``".mkv"`` on
    every version, and a trailing dot is no extension.

    Args:
        name: Final component of a path.

    Returns:
        The extension, dot included, or ``""``.
    """
    stem, dot, extension = name.lstrip(".").rpartition(".")
    return f"{dot}{extension}" if stem and extension else ""
