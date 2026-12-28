"""The repository's Gitleaks configuration keeps real detectors active.

A Gitleaks config file replaces the built-in rules unless it extends them, so a
file holding only a title and an allowlist scans everything and finds nothing
(#354). The first test reads the file and runs everywhere. The others run the
real scanner where it is installed; the pytest jobs in CI do not install it.

The token-shaped value is inert, assembled at run time and written only below
``tmp_path``. No assertion message contains it.
"""

from __future__ import annotations

import shutil
import string
import tomllib
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

from tests.script_runner import run_script

_CONFIG = Path(__file__).resolve().parents[1] / ".gitleaks.toml"
_GITLEAKS = shutil.which("gitleaks")
_needs_gitleaks = pytest.mark.skipif(
    _GITLEAKS is None,
    reason="gitleaks is not on PATH; the lint job runs the scanner itself",
)


def _write_synthetic_key(directory: Path) -> None:
    """Write a file holding an inert value shaped like an AWS access key ID.

    Args:
        directory: Directory below ``tmp_path`` that will be scanned.
    """
    value = "AKIA" + string.ascii_uppercase[:16]
    (directory / "settings.txt").write_text(f"{value}\n", encoding="utf-8")


def _scan(source: Path, *args: str) -> tuple[int, str]:
    """Scan a directory the way lintro does, with redacted output.

    The environment carries no ``GITLEAKS_CONFIG*`` variable: those outrank a
    config file found in the scanned directory.

    Args:
        source: Directory to scan, also the working directory.
        *args: Further command-line arguments.

    Returns:
        The exit status and the scanner's log.
    """
    result = run_script(
        [
            str(_GITLEAKS),
            "detect",
            "--source",
            str(source),
            "--no-git",
            "--redact",
            "--no-banner",
            *args,
        ],
        env={"HOME": str(source)},
        cwd=source,
        timeout=60,
    )
    return result.returncode, result.stderr


def _lower_keys(table: dict[str, Any]) -> dict[str, Any]:
    """Lower-case a table's keys, as Gitleaks reads them.

    Args:
        table: Parsed TOML table.

    Returns:
        The table with lower-case keys at its top level.
    """
    return {key.lower(): value for key, value in table.items()}


def test_gitleaks_config_extends_default_rules() -> None:
    """The config inherits every built-in rule and exempts nothing."""
    config = _lower_keys(tomllib.loads(_CONFIG.read_text(encoding="utf-8")))

    # Exactly this table: no other config file and no disabled rule. The string
    # "false" must fail too, because Gitleaks reads it as off.
    assert_that(_lower_keys(config.get("extend", {}))).described_as(
        "[extend]; without useDefault = true no built-in rule runs"
    ).is_equal_to({"usedefault": True})
    for scope in (config, *map(_lower_keys, config.get("rules", []))):
        assert_that(scope).described_as(
            "allowlists; a new one needs a narrow, existing path and a reason"
        ).does_not_contain_key("allowlist", "allowlists")


@_needs_gitleaks
def test_repo_config_detects_synthetic_key(tmp_path: Path) -> None:
    """The config passed with ``--config`` finds a token-shaped value."""
    _write_synthetic_key(tmp_path)

    returncode, log = _scan(tmp_path, "--config", str(_CONFIG))

    # A config error also exits 1, so the finding itself is asserted too.
    assert_that(log).contains("leaks found: 1")
    assert_that(returncode).is_equal_to(1)


@_needs_gitleaks
def test_auto_discovered_config_detects_synthetic_key(tmp_path: Path) -> None:
    """The config found in the scanned directory, as in lintro's run, works too."""
    _write_synthetic_key(tmp_path)
    shutil.copy(_CONFIG, tmp_path / ".gitleaks.toml")

    returncode, log = _scan(tmp_path)

    assert_that(log).contains("leaks found: 1")
    assert_that(returncode).is_equal_to(1)


@_needs_gitleaks
def test_clean_directory_passes(tmp_path: Path) -> None:
    """The restored rules do not flag an inert file."""
    (tmp_path / "notes.txt").write_text("nothing secret here\n", encoding="utf-8")

    returncode, log = _scan(tmp_path, "--config", str(_CONFIG))

    assert_that(log).contains("no leaks found")
    assert_that(returncode).is_equal_to(0)
