"""Strict decoders for the fields of serialized pipeline commands.

A decoder takes one JSON value and returns the field value, or raises
:class:`ValueError`. It never converts between types: a wrongly decoded field
can later move or delete the wrong file, so ``"false"``, ``0`` and ``null`` are
not booleans and ``true`` is not an integer.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import MISSING, Field, fields
from pathlib import Path, PurePath
from typing import Any

from winnow.fs import BackupOptions

Decoder = Callable[[object], object]
"""Turns one JSON value into a field value or raises :class:`ValueError`."""


def decode_bool(value: object) -> bool:
    """Return a JSON boolean unchanged.

    Args:
        value: Decoded JSON value.

    Returns:
        The boolean.

    Raises:
        ValueError: When the value is not a boolean.
    """
    if not isinstance(value, bool):
        raise ValueError(_expected("a boolean", value))
    return value


def decode_int(value: object) -> int:
    """Return a JSON integer unchanged.

    Args:
        value: Decoded JSON value.

    Returns:
        The integer.

    Raises:
        ValueError: When the value is not an integer; booleans are not integers.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(_expected("an integer", value))
    return value


def decode_str(value: object) -> str:
    """Return a JSON string unchanged.

    Args:
        value: Decoded JSON value.

    Returns:
        The string, which may be empty.

    Raises:
        ValueError: When the value is not a string.
    """
    if not isinstance(value, str):
        raise ValueError(_expected("a string", value))
    return value


def decode_path(value: object) -> Path:
    """Return the path named by a JSON string.

    A relative path stays relative, as it was recorded; it is not resolved.
    Records hold paths as :class:`~pathlib.Path` spells them. Any other
    spelling is refused, because reading it could name another file:
    ``Path("photo.jpg/.")`` is ``photo.jpg``.

    Args:
        value: Decoded JSON value.

    Returns:
        The path.

    Raises:
        ValueError: When the value is not a string, cannot name a file, or is
            not spelled as a recorded path.
    """
    text = _decode_filename_text(value)
    if not text:
        raise ValueError("expected a non-empty path")
    path = Path(text)
    if not _is_recorded_spelling(path, text):
        raise ValueError(f"expected a path spelled '{path}'")
    return path


def decode_backup(value: object) -> bool | BackupOptions:
    """Return a backup flag or the backup options held by a JSON object.

    Args:
        value: Decoded JSON value.

    Returns:
        The flag, or the decoded options.

    Raises:
        ValueError: When the value is neither, or an option is malformed.
    """
    if isinstance(value, bool):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(_expected("a boolean or backup options", value))
    return BackupOptions(
        **decode_fields(fields(BackupOptions), _BACKUP_DECODERS, value),
    )


def decode_fields(
    specs: tuple[Field[Any], ...],
    decoders: Mapping[str, Decoder],
    payload: Mapping[str, object],
) -> dict[str, Any]:
    """Decode a payload into constructor arguments for a dataclass.

    An omitted field is left out of the result, so the constructor applies its
    default.

    Args:
        specs: Fields of the dataclass.
        decoders: Decoder for each constructor field.
        payload: Serialized field values.

    Returns:
        Decoded values keyed by field name.

    Raises:
        ValueError: When a field is unknown, malformed, has no decoder, or is
            missing without having a default.
    """
    init_specs = [spec for spec in specs if spec.init]
    unknown = payload.keys() - {spec.name for spec in init_specs}
    if unknown:
        raise ValueError(f"unknown field(s) {', '.join(sorted(map(repr, unknown)))}")
    values: dict[str, Any] = {}
    for spec in init_specs:
        decoder = decoders.get(spec.name)
        if decoder is None:
            raise ValueError(f"field '{spec.name}' has no decoder")
        if spec.name in payload:
            try:
                values[spec.name] = decoder(payload[spec.name])
            except ValueError as error:
                raise ValueError(f"field '{spec.name}': {error}") from error
        elif spec.default is MISSING and spec.default_factory is MISSING:
            raise ValueError(f"missing required field '{spec.name}'")
    return values


def _is_recorded_spelling(path: PurePath, text: str) -> bool:
    """Return whether a record holding ``text`` was written for ``path``.

    Python 3.11 writes some Windows network roots without the final separator
    that later versions add. No other path ends in one.
    """
    return str(path) in (text, f"{text}\\")


def _decode_directory(value: object) -> Path | None:
    """Return the backup directory, where ``null`` means the default one."""
    return None if value is None else decode_path(value)


def _decode_filename_text(value: object) -> str:
    """Return a string that the operating system accepts in a file name."""
    text = decode_str(value)
    if "\0" in text:
        raise ValueError("expected text without NUL characters")
    # Undecodable names round-trip as surrogate escapes; other lone surrogates
    # raise UnicodeEncodeError, a ValueError.
    os.fsencode(text)
    return text


def _expected(wanted: str, value: object) -> str:
    """Describe a value of the wrong type."""
    return f"expected {wanted}, got {type(value).__name__}"


_BACKUP_DECODERS: Mapping[str, Decoder] = {
    "enabled": decode_bool,
    "directory": _decode_directory,
    "suffix": _decode_filename_text,
}


__all__ = [
    "Decoder",
    "decode_backup",
    "decode_bool",
    "decode_fields",
    "decode_int",
    "decode_path",
    "decode_str",
]
