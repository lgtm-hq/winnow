"""Offline checks for the generated lgtm-ci egress reference."""

from __future__ import annotations

import json
import os
import runpy
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

from tests.script_runner import run_script

_ROOT = Path(__file__).resolve().parents[1]
_REFERENCE = Path("tests/data/egress.json")
_PRESETS = Path("scripts/ci/lib/egress/presets.sh")
_WORKFLOW = Path(".github/workflows/reusable-example.yml")


def test_both_workflow_checks_use_the_generated_data(tmp_path: Path) -> None:
    """Changing just the reference must change both tests' view of the pin."""
    data = json.loads((_ROOT / _REFERENCE).read_text())
    data["commit"] = "a" * 40
    data["hosts"]["docker"] = ["example.org:443"]
    row = data["workflows"]["reusable-docker.yml"]
    row.update(default="example", accepted=["example"])
    target = tmp_path / _REFERENCE
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(data))

    def load(filename: str) -> dict[str, Any]:
        """Load a fresh copy beside the modified reference."""
        path = shutil.copy(_ROOT / "tests" / filename, target.parent.parent)
        return runpy.run_path(str(path))

    hosts = load("test_workflow_egress_allowlists.py")
    callers = load("test_caller_egress_presets_workflow.py")
    assert_that(hosts["_LGTM_CI_COMMIT"]).is_equal_to(data["commit"])
    assert_that(callers["_LGTM_CI_COMMIT"]).is_equal_to(data["commit"])
    assert_that(hosts["_PRESET_HOSTS"]["docker"]).is_equal_to({"example.org:443"})
    presets = callers["_TABLE"]["reusable-docker.yml"]
    assert_that(presets.default).is_equal_to("example")
    assert_that(presets.accepted).is_equal_to({"example"})


def _git(root: Path, *args: str) -> str:
    """Run Git in the fixture source, independent of the developer's settings."""
    return run_script(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        cwd=root / "source",
        timeout=10,
        check=True,
    ).stdout.strip()


@pytest.fixture
def checkout(tmp_path: Path) -> str:
    """Pin one local caller to an isolated Git fixture with two presets."""
    source = tmp_path / "source"
    presets = source / _PRESETS
    presets.parent.mkdir(parents=True)
    presets.write_text(
        """egress_preset_names() { echo docker; echo python-dist; }
egress_preset_endpoints() {
    case "$1" in
        docker) echo docker.example:443 ;;
        python-dist) echo pypi.org:443; echo test.pypi.org:443 ;;
    esac
}
""",
    )
    workflow = source / _WORKFLOW
    workflow.parent.mkdir(parents=True)
    workflow.write_text(
        "  # lgtm-ci-egress-accepts: docker,python-dist\n"
        "  preset: ${{ inputs.egress-preset || 'python-dist' }}\n",
    )

    _git(tmp_path, "init")
    _git(tmp_path, "add", str(_PRESETS), str(_WORKFLOW))
    _git(tmp_path, "commit", "-m", "v1")
    commit = _git(tmp_path, "rev-parse", "HEAD")
    caller = tmp_path / ".github/workflows/caller.yaml"
    caller.parent.mkdir(parents=True)
    caller.write_text(
        f"jobs:\n  call:\n    uses: lgtm-hq/lgtm-ci/{_WORKFLOW}@{commit}\n"
    )
    return commit


def _generate(root: Path, commit: str, *options: str, success: bool = True) -> str:
    """Run the generator from the fixture repository and check its exit status."""
    result = run_script(
        [
            sys.executable,
            "-m",
            "scripts.ci.egress_reference",
            "source",
            commit,
            *options,
        ],
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(_ROOT)},
        cwd=root,
        timeout=30,
    )
    assert_that(result.returncode == 0).described_as(result.stderr).is_equal_to(success)
    return result.stdout if success else result.stderr


def test_generator_reads_the_pinned_blobs(tmp_path: Path, checkout: str) -> None:
    """Editing source files cannot change the evaluated hosts or the selector."""
    output = _generate(tmp_path, checkout)
    data = json.loads(output)
    assert_that(data["commit"]).is_equal_to(checkout)
    assert_that(data["workflows"]).is_equal_to(
        {
            _WORKFLOW.name: {
                "default": "python-dist",
                "accepted": ["docker", "python-dist"],
            }
        }
    )
    assert_that(data["hosts"]["docker"]).is_equal_to(["docker.example:443"])
    assert_that(data["hosts"]["python-dist"]).is_equal_to(
        ["pypi.org:443", "test.pypi.org:443"]
    )
    reference = tmp_path / _REFERENCE
    reference.parent.mkdir(parents=True)
    reference.write_text(output)
    _generate(tmp_path, checkout, "--check")
    (tmp_path / "source" / _PRESETS).write_text("exit 1\n")
    (tmp_path / "source" / _WORKFLOW).write_text("# no selectors\n")
    _generate(tmp_path, checkout, "--check")
    # A later commit on the checked-out branch must not be read either.
    _git(tmp_path, "commit", "-am", "v2")
    assert_that(_git(tmp_path, "rev-parse", "HEAD")).is_not_equal_to(checkout)
    _generate(tmp_path, checkout, "--check")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('"docker.example:443"', '"docker.example:443", "pypi.org:443"'),
        (', "test.pypi.org:443"', ""),
    ],
    ids=["invented-docker-host", "missing-python-dist-host"],
)
def test_check_rejects_edited_hosts(
    tmp_path: Path, checkout: str, before: str, after: str
) -> None:
    """Check each JSON mutation separately with a clean source checkout."""
    output = _generate(tmp_path, checkout)
    reference = tmp_path / _REFERENCE
    reference.parent.mkdir(parents=True)
    reference.write_text(output.replace(before, after))
    error = _generate(tmp_path, checkout, "--check", success=False)
    assert_that(error).contains("differs", checkout)


def test_generator_requires_the_pinned_commit(tmp_path: Path, checkout: str) -> None:
    """Refuse a mismatched pin and a source checkout missing the requested pin."""
    missing = "0" * 40
    error = _generate(tmp_path, missing, success=False)
    assert_that(error).contains("pins", checkout)
    caller = tmp_path / ".github/workflows/caller.yaml"
    caller.write_text(caller.read_text().replace(checkout, missing))
    error = _generate(tmp_path, missing, success=False)
    assert_that(error).contains("git cat-file")
