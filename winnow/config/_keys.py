"""Dotted setting names shared by file edits and in-memory changes."""

from __future__ import annotations

from winnow.exceptions import ConfigError


def _key_parts(key: str) -> list[str]:
    """Split a dotted key into its non-empty parts.

    Raises:
        ConfigError: If the key has no parts.
    """
    key_parts = [part for part in key.split(".") if part]
    if not key_parts:
        raise ConfigError(
            "Configuration key cannot be empty",
            operation="set_config",
            details={"key": key},
        )
    return key_parts
