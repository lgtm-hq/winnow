"""Tests for the ``winnow init`` command."""

from __future__ import annotations

import os
import stat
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
    assert_that(result.stdout).contains("Replace all settings")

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


def test_init_json_config_loads(tmp_path: Path) -> None:
    """A JSON config contains just the chosen hash algorithm."""
    path = tmp_path / "café.json"
    result = CliRunner().invoke(main, ["init", "--config", str(path)], input="phash\n")

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(path.read_bytes()).is_equal_to(b'{\n  "hash_algorithm": "phash"\n}\n')
    assert_that(load_config(path).hash_algorithm).is_equal_to(HashAlgorithm.PHASH)


@pytest.mark.parametrize("suffix", [".toml", ".TML", ".ini", ".py"])
@pytest.mark.parametrize("existing", [True, False])
def test_init_refuses_toml_before_prompting(
    tmp_path: Path,
    suffix: str,
    existing: bool,
) -> None:
    """Unwritable formats fail before either prompt and leave no changes."""
    path = tmp_path / f"settings{suffix}"
    original = b"workers = 7\r\n"
    if existing:
        path.write_bytes(original)

    result = CliRunner().invoke(main, ["init", "--config", str(path)])

    assert_that(result.exit_code).is_equal_to(ExitCode.FAILURE)
    assert_that(result.stdout).is_empty()
    if suffix in {".toml", ".TML"}:
        assert_that(result.stderr).contains("init cannot write TOML").does_not_contain(
            "config set",
        )
    else:
        assert_that(result.stderr).contains("config files are not supported")
    if existing:
        assert_that(path.read_bytes()).is_equal_to(original)
    else:
        assert_that(path.exists()).is_false()


def test_init_yes_keeps_link_and_permissions(tmp_path: Path) -> None:
    """Overwriting through a link updates its target without changing its mode."""
    target = tmp_path / "settings.yaml"
    target.write_bytes(b"workers: 7\n")
    target.chmod(0o644)
    link = tmp_path / "link.yaml"
    link.symlink_to(target)

    result = CliRunner().invoke(
        main,
        ["init", "--yes", "--config", str(link)],
        input="phash\n",
    )

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(link.is_symlink()).is_true()
    assert_that(target.read_bytes()).is_equal_to(b"hash_algorithm: phash\n")
    assert_that(stat.S_IMODE(target.stat().st_mode)).is_equal_to(0o644)


@pytest.mark.parametrize(
    ("destination", "message"),
    [
        ("missing.yaml", "cannot resolve"),
        ("settings.json", "same format"),
        ("../outside.yaml", "outside"),
        ("protected.yaml", "not writable"),
    ],
)
def test_init_refuses_before_asking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str, message: str
) -> None:
    """Check links and permissions before asking to overwrite or choose a hash."""
    folder = tmp_path / "configs"
    folder.mkdir()
    monkeypatch.chdir(folder)
    path = Path("config.yaml")
    target = Path(destination)
    if destination != "missing.yaml":
        target.write_bytes(b"{}")
    if destination == "protected.yaml":
        path = target
        monkeypatch.setattr(
            "winnow.config._writer.os.access", lambda p, mode: mode != os.W_OK
        )
    else:
        path.symlink_to(target)
    result = CliRunner().invoke(
        main, ["init", "--config", str(path)], env={"COLUMNS": "512"}
    )
    assert_that(result.exit_code).is_equal_to(ExitCode.FAILURE)
    assert_that(result.stdout).is_empty()
    assert_that(result.stderr).contains(message)
    if destination.startswith(".."):
        assert_that(result.stderr).contains(f"edit {target.resolve()} directly")
