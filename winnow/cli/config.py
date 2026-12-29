"""``winnow config`` command group for inspecting and editing configuration."""

from __future__ import annotations

import json
from pathlib import Path

import click

from winnow.cli.standards import config_path_option, dry_run_option, yes_option
from winnow.config import (
    cwd_config_path,
    find_config_path,
    load_config,
    render_config_yaml,
    reset_config,
    set_config_value,
    validate_config,
)
from winnow.config._shape import MAX_DEPTH, text_depth
from winnow.config._writer import check_config_target
from winnow.exceptions import ConfigError

__all__ = ["config"]

_SHOW_FORMATS = ("yaml", "json")


def _parse_value(raw: str, *, key: str) -> object:
    """Parse a raw CLI value into a JSON-native type when possible.

    Args:
        raw: Raw string value supplied on the command line.
        key: The key being set, for the error.

    Returns:
        The parsed value, or the original string when it is not valid JSON.

    Raises:
        ConfigError: If the value's brackets nest more than ``MAX_DEPTH``
            deep, measured before ``json`` recurses once per level.
    """
    if text_depth(raw) > MAX_DEPTH:
        raise ConfigError(
            f"config set cannot write {key}: the value nests more than "
            f"{MAX_DEPTH} levels deep",
            operation="set_config",
            details={"key": key},
        )
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


@click.group(name="config")
def config() -> None:
    """Inspect and edit the Winnow configuration file."""


@config.command(name="show")
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(_SHOW_FORMATS),
    default="yaml",
    show_default=True,
    help="Output format.",
)
@config_path_option()
def show(
    *,
    output_format: str,
    config_path: Path | None,
) -> None:
    """Show the effective configuration, merging defaults and overrides.

    \f

    Args:
        output_format: Rendering format for the configuration.
        config_path: Explicit configuration file path.

    Raises:
        ConfigError: If the configuration cannot be loaded.
    """
    config_model = load_config(config_path=config_path)

    if output_format == "json":
        click.echo(json.dumps(config_model.model_dump(mode="json"), indent=2))
        return
    click.echo(render_config_yaml(config_model), nl=False)


@config.command(name="set")
@click.argument("key")
@click.argument("value")
@config_path_option()
def set_value(
    *,
    key: str,
    value: str,
    config_path: Path | None,
) -> None:
    """Set a dotted configuration key and persist the validated result.

    \f

    Args:
        key: Dotted configuration key, such as ``cache.enabled``.
        value: New value; parsed as JSON when possible, else kept as a string.
        config_path: Explicit configuration file path.

    Raises:
        ConfigError: If the key or value is rejected by validation.
    """
    set_config_value(
        key=key,
        value=_parse_value(value, key=key),
        config_path=config_path,
    )

    target = config_path if config_path is not None else find_config_path()
    click.echo(f"Set {key} in {target}")


@config.command(name="reset")
@dry_run_option()
@yes_option()
@config_path_option()
def reset(
    *,
    dry_run: bool,
    yes: bool,
    config_path: Path | None,
) -> None:
    """Reset the configuration file to validated defaults.

    \f

    Args:
        dry_run: Report the target file without writing anything.
        yes: Skip the confirmation prompt when true.
        config_path: Explicit configuration file path.

    Raises:
        ConfigError: If the configuration cannot be written.
    """
    target = config_path or find_config_path() or cwd_config_path()
    check_config_target(target, command="config reset")
    if dry_run:
        click.echo(f"Would reset configuration to defaults at {target}")
        return
    if not yes:
        click.confirm(
            "Reset configuration to defaults?",
            abort=True,
        )
    reset_config(config_path=target)

    click.echo(f"Reset configuration to defaults at {target}")


@config.command(name="validate")
@config_path_option()
def validate(
    *,
    config_path: Path | None,
) -> None:
    """Validate a configuration source and report the result.

    \f

    Args:
        config_path: Explicit configuration file path.

    Raises:
        ConfigError: If the configuration is invalid.
    """
    resolved = config_path if config_path is not None else find_config_path()
    if resolved is None:
        click.echo("No configuration file found; defaults are valid.")
        return
    validate_config(config_path=resolved)

    click.echo(f"Configuration at {resolved} is valid.")
