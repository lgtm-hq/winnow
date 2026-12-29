"""Validated, all-or-nothing changes to an in-memory configuration."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel

from winnow.config._keys import _key_parts
from winnow.config._reader import validate_config_data
from winnow.exceptions import ConfigError
from winnow.models.config import WinnowConfig


def _restore_explicit_fields(
    original: BaseModel,
    result: BaseModel,
    paths: set[tuple[str, ...]],
) -> None:
    """Keep dynamic defaults from the full dump without marking them as explicit."""
    result.model_fields_set.intersection_update(
        original.model_fields_set.union(path[0] for path in paths),
    )
    for name, value in original:
        if isinstance(value, BaseModel) and (name,) not in paths:
            _restore_explicit_fields(
                value,
                getattr(result, name),
                {path[1:] for path in paths if path[0] == name},
            )


def with_changes(config: WinnowConfig, changes: Mapping[str, object]) -> WinnowConfig:
    """Return a new validated config with dotted-key changes applied.

    Args:
        config: Original configuration, left unchanged on success or failure.
        changes: Values to replace together, keyed as for `config set`.

    Returns:
        A new configuration validated after applying every change.

    Raises:
        ConfigError: If keys are invalid, overlap or fail validation.
    """
    keys: dict[tuple[str, ...], str] = {}
    for key in changes:
        if not isinstance(key, str):
            raise ConfigError(f"Invalid configuration key: {key!r}")
        path = tuple(_key_parts(key.lower()))
        if path in keys:
            raise ConfigError(f"Conflicting keys: {keys[path]!r} and {key!r}")
        keys[path] = key

    data = config.model_dump(mode="python")
    for path, key in keys.items():
        current = data
        for depth, part in enumerate(path[:-1], start=1):
            parent = path[:depth]
            if parent in keys:
                raise ConfigError(f"Conflicting keys: {keys[parent]!r} and {key!r}")
            nested = current.get(part)
            if not isinstance(nested, dict):
                raise ConfigError(f"Invalid configuration key: {key!r}")
            current = nested
        current[path[-1]] = changes[key]

    try:
        result = validate_config_data(data)
    except ConfigError as exc:
        raise ConfigError(
            f"Invalid configuration changes: {', '.join(changes)}",
            operation=exc.context.operation,
            details=exc.context.details,
        ) from exc
    _restore_explicit_fields(config, result, set(keys))
    return result
