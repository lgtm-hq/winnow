"""Type-check in CI with the locked dependencies, not lintro's container (#367).

The quality job's mypy runs in an image without winnow's dependencies, so it
missed an error that every local run reported. The ``type-check`` job runs the
project's own mypy configuration in an environment built from ``uv.lock``.
``test_direct_harden_runner_jobs.py`` checks its hardening steps.
"""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from assertpy import assert_that

_ROOT = Path(__file__).resolve().parents[1]
_QUALITY_CI = _ROOT / ".github" / "workflows" / "quality-ci.yml"
_JOB = "type-check"
# The owner approved exactly these hosts on #367.
_HOSTS = {
    "github.com:443",
    "api.github.com:443",
    "objects.githubusercontent.com:443",
    "release-assets.githubusercontent.com:443",
    "releases.astral.sh:443",
    "pypi.org:443",
    "files.pythonhosted.org:443",
}
_COMMANDS = ["uv sync --frozen --dev", "uv run --frozen mypy"]


def _job() -> dict[str, Any]:
    """Return the parsed type-check job.

    Returns:
        The job's mapping.
    """
    workflow = yaml.safe_load(_QUALITY_CI.read_text())
    return cast(dict[str, Any], workflow["jobs"][_JOB])


def _assert_type_check(job: dict[str, Any]) -> None:
    """Require the locked mypy run, always on, with no standing.

    Args:
        job: The parsed type-check job.
    """
    assert_that(job.get("permissions")).is_equal_to({"contents": "read"})
    # A skipped job, or one that may fail, would let the gate pass.
    for key in ("if", "needs", "continue-on-error", "env", "defaults", "container"):
        assert_that(job).described_as(key).does_not_contain_key(key)
    assert_that(yaml.safe_dump(job)).does_not_contain("secrets.")

    steps = cast(list[dict[str, Any]], job["steps"])
    assert_that(set(steps[0]["with"]["allowed-endpoints"].split())).is_equal_to(_HOSTS)
    commands = [step for step in steps if str(step.get("run", "")).startswith("uv ")]
    assert_that([step["run"] for step in commands]).is_equal_to(_COMMANDS)
    for step in commands:
        assert_that(set(step)).is_equal_to({"name", "run"})


def test_the_type_check_job_runs_the_locked_mypy() -> None:
    """The job syncs from the lock and runs mypy with the project config."""
    _assert_type_check(_job())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("if", "github.event_name == 'push'"),
        ("continue-on-error", True),
        ("permissions", {"contents": "write"}),
        ("env", {"MYPYPATH": "stubs"}),
    ],
)
def test_a_type_check_job_that_can_be_bypassed_fails(key: str, value: object) -> None:
    """Reject a job that can be skipped, ignored, widened or redirected.

    Args:
        key: The job key to set.
        value: A value that must be rejected.
    """
    job = _job()
    job[key] = value
    with pytest.raises(AssertionError):
        _assert_type_check(job)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("uv sync --frozen --dev", "uv sync --dev"),
        ("uv run --frozen mypy", "uv run --frozen mypy --ignore-missing-imports"),
        ("uv run --frozen mypy", "uv run --frozen mypy || true"),
    ],
)
def test_a_weaker_type_check_command_fails(old: str, new: str) -> None:
    """Reject an unfrozen sync and a mypy run that hides errors.

    Args:
        old: The command to replace.
        new: The weaker command.
    """
    job = copy.deepcopy(_job())
    step = next(step for step in job["steps"] if step.get("run") == old)
    step["run"] = new
    with pytest.raises(AssertionError):
        _assert_type_check(job)


def test_an_extra_host_fails() -> None:
    """A host beyond the approved list needs the owner's decision first."""
    job = copy.deepcopy(_job())
    job["steps"][0]["with"]["allowed-endpoints"] += "example.org:443\n"
    with pytest.raises(AssertionError):
        _assert_type_check(job)


def test_the_project_config_covers_the_package_its_tests_and_scripts() -> None:
    """``mypy`` with no arguments must check all three trees, strictly."""
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text())["tool"]["mypy"]
    assert_that(config["files"]).is_equal_to(["winnow", "tests", "scripts"])
    assert_that(config["strict"]).is_true()
    assert_that(config).does_not_contain_key("ignore_missing_imports", "ignore_errors")
