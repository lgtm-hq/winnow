"""Tests for the ``winnow init`` command."""

from __future__ import annotations

from pathlib import Path

import pytest
from assertpy import assert_that
from click.testing import CliRunner

from winnow.cli import main
from winnow.cli.errors import ExitCode
from winnow.config import CONFIG_FILE_NAME, load_config
from winnow.exceptions import ConfigError
from winnow.models.enums import HashAlgorithm, SortOrder


def test_init_does_not_prompt_for_unread_settings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A hash choice alone creates a config that loads without warnings."""
    config_path = tmp_path / CONFIG_FILE_NAME

    result = CliRunner().invoke(
        main,
        ["init", "--config", str(config_path)],
        input="phash\n",
    )

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(result.output).contains("Hash algorithm").does_not_contain(
        "Sort order",
        "Worker threads",
        "source directory",
        "dry-run",
    )
    assert_that(result.stdout).ends_with(f"Created configuration at {config_path}\n")
    assert_that(config_path.read_text(encoding="utf-8")).is_equal_to(
        "hash_algorithm: phash\n",
    )
    config_model = load_config(config_path=config_path)
    assert_that(config_model.hash_algorithm).is_equal_to(HashAlgorithm.PHASH)
    assert_that(caplog.messages).is_empty()


def test_init_makes_no_dry_run_promise(tmp_path: Path) -> None:
    """Accept every default, including any prompts following the hash choice."""
    config_path = tmp_path / CONFIG_FILE_NAME

    result = CliRunner().invoke(
        main,
        ["init", "--config", str(config_path)],
        input="\n" * 5,
    )

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(result.output).does_not_contain("only preview changes")
    config_model = load_config(config_path=config_path)
    assert_that(config_model.hash_algorithm).is_equal_to(HashAlgorithm.SHA256)
    assert_that(config_model.source_dirs).is_equal_to(())


def test_init_aborts_when_overwrite_declined(tmp_path: Path) -> None:
    """``init`` preserves an existing config when overwrite is declined."""
    config_path = tmp_path / CONFIG_FILE_NAME
    original = (
        "source_dirs: [/data/media]\nsort_order: by_size\nworkers: 7\ndry_run: false\n"
    )
    config_path.write_text(original, encoding="utf-8")

    result = CliRunner().invoke(
        main,
        ["init", "--config", str(config_path)],
        input="n\n",
    )

    assert_that(result.exit_code).is_equal_to(ExitCode.FAILURE)
    assert_that(config_path.read_text(encoding="utf-8")).is_equal_to(original)
    config_model = load_config(config_path=config_path)
    assert_that(config_model.source_dirs).is_equal_to((Path("/data/media"),))
    assert_that(config_model.sort_order).is_equal_to(SortOrder.BY_SIZE)
    assert_that(config_model.workers).is_equal_to(7)
    assert_that(config_model.dry_run).is_false()


def test_init_yes_overwrites_existing_config(tmp_path: Path) -> None:
    """``init --yes`` skips only the overwrite confirmation."""
    config_path = tmp_path / CONFIG_FILE_NAME
    config_path.write_text("workers: 7\n", encoding="utf-8")

    result = CliRunner().invoke(
        main,
        ["init", "--yes", "--config", str(config_path)],
        input="phash\n",
    )

    assert_that(result.exit_code).is_equal_to(0)
    config_model = load_config(config_path=config_path)
    assert_that(config_model.hash_algorithm).is_equal_to(HashAlgorithm.PHASH)
    assert_that(config_model.workers).is_equal_to(1)


def test_init_checks_companion_before_overwriting(tmp_path: Path) -> None:
    """An invalid local override must leave the original config intact."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("workers: 7\n", encoding="utf-8")
    (tmp_path / "config.local.yaml").write_text("workers: 0\n", encoding="utf-8")

    result = CliRunner().invoke(
        main,
        ["init", "--config", str(config_path)],
        input="y\nphash\n",
    )

    assert_that(result.exit_code).is_equal_to(ExitCode.FAILURE)
    assert_that(result.stderr).contains("Invalid Winnow configuration")
    assert_that(config_path.read_text(encoding="utf-8")).is_equal_to("workers: 7\n")


def test_init_reports_config_error_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``init`` lets a ``ConfigError`` reach the root handler's stderr panel."""
    config_path = tmp_path / CONFIG_FILE_NAME

    def fail(*, config_path: Path, hash_algorithm: str) -> None:
        raise ConfigError(
            "disk full",
            operation="generate_config",
            file_path=config_path,
        )

    monkeypatch.setattr("winnow.cli.init.write_init_config", fail)

    result = CliRunner().invoke(
        main,
        ["init", "--config", str(config_path)],
        input="\n",
    )

    assert_that(result.exit_code).is_equal_to(ExitCode.FAILURE)
    assert_that(result.stderr).contains("disk full")
    assert_that(result.stderr).contains("operation: generate_config")
    assert_that(result.stderr).contains("winnow init")
    assert_that(result.stdout).does_not_contain("Created configuration")
    assert_that(config_path.exists()).is_false()
