"""``winnow init`` command that guides first-run configuration setup."""

from __future__ import annotations

from pathlib import Path

import click

from winnow.cli.standards import config_path_option, yes_option
from winnow.config import cwd_config_path
from winnow.config._editor import writable_format
from winnow.config._writer import write_init_config
from winnow.models.enums import HashAlgorithm

__all__ = ["init"]

_HASH_CHOICES = tuple(algorithm.value for algorithm in HashAlgorithm)


@click.command(name="init")
@yes_option()
@config_path_option()
def init(
    *,
    yes: bool,
    config_path: Path | None,
) -> None:
    """Create a configuration file through guided prompts.

    \f

    Args:
        yes: Overwrite an existing configuration file without prompting.
        config_path: Explicit configuration file path.

    Raises:
        ConfigError: If the configuration cannot be created.
    """
    target = config_path if config_path is not None else cwd_config_path()
    writable_format(target, command="init")
    if target.exists() and not yes:
        click.confirm(
            f"Replace all settings in {target}?",
            abort=True,
        )

    hash_algorithm = click.prompt(
        "Hash algorithm",
        type=click.Choice(_HASH_CHOICES),
        default=HashAlgorithm.SHA256.value,
    )
    write_init_config(config_path=target, hash_algorithm=hash_algorithm)
    click.echo(f"Created configuration at {target}")
