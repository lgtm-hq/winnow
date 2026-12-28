"""The settings of the whole suite: required formats and shared pictures (#406)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from assertpy import assert_that

from tests import relationship_support
from tests.conftest import skipped_formats
from tests.script_runner import run_script

_ROOT = Path(__file__).parents[1]
_EMPTY = '{"sources": [], "cases": []}'
_SUITE = f"""
import pytest
from pathlib import Path
from tests import relationship_support

def generate(directory, capabilities):
    with open("generated.txt", "a") as log:
        log.write("once ")
    (directory / "manifest.json").write_text('{_EMPTY}')

relationship_support.generate_relationship_cases = generate

@pytest.mark.parametrize("number", range(8))
def test_pictures(relationship_cases, number):
    assert (relationship_cases.directory / "manifest.json").exists()

@pytest.mark.needs_heic
def test_heic():
    pass

@pytest.mark.needs_webp
@pytest.mark.parametrize("number", range(4))
def test_webp(number):
    pytest.skip("cannot be written here")
"""


@pytest.mark.parametrize(
    ("environ", "ran", "missing"),
    [
        ({"WINNOW_REQUIRE_FORMATS": "heic, WebP"}, {"heic": False}, ["heic"]),
        ({"WINNOW_REQUIRE_FORMATS": "heic,webp"}, {"webp": False}, ["webp"]),
        ({"GITHUB_ACTIONS": "true"}, {"heic": False, "webp": True}, ["heic"]),
        ({"GITHUB_ACTIONS": "true"}, {"heic": True, "webp": False}, ["webp"]),
        ({"GITHUB_ACTIONS": "true"}, {}, []),
        ({"WINNOW_REQUIRE_FORMATS": "webp"}, {"heic": False}, []),
        ({}, {"heic": False, "webp": False}, []),
    ],
    ids=[
        "named-heic",
        "named-webp",
        "actions-heic",
        "actions-webp",
        "no-such-test",
        "other-format-named",
        "reduced-environment",
    ],
)
def test_a_required_format_must_not_be_skipped_everywhere(
    environ: dict[str, str],
    ran: dict[str, bool],
    missing: list[str],
) -> None:
    """Only a required format whose every test was skipped is missing.

    Args:
        environ: The environment of the run.
        ran: Whether a test of each format really ran.
        missing: What the run has to complain about.
    """
    assert_that(skipped_formats(environ, ran)).is_equal_to(missing)


def test_an_unknown_required_format_is_refused() -> None:
    """A typo cannot turn the check off."""
    with pytest.raises(pytest.UsageError, match="heif"):
        skipped_formats({"WINNOW_REQUIRE_FORMATS": "heif"}, {})


@pytest.mark.parametrize("processes", [0, 3])
def test_a_real_run_shares_pictures_and_requires_formats(
    tmp_path: Path,
    processes: int,
) -> None:
    """Pictures are made once and deleted; nothing else is; the run fails for WebP.

    The environment looks like that of a parallel process of another run.

    Args:
        tmp_path: Holds a small suite that uses this suite's settings.
        processes: Parallel test processes; 0 runs the suite in one.
    """
    conftest = Path(__file__).with_name("conftest.py").read_text(encoding="utf-8")
    (tmp_path / "conftest.py").write_text(conftest)
    (tmp_path / "test_small.py").write_text(_SUITE)
    temporary = tmp_path / "temporary"
    kept = temporary / "relationship-cases" / "keep.txt"
    kept.parent.mkdir(parents=True)
    kept.write_text("mine")
    dropped = ("PYTEST_", "COV_", "WINNOW_REQUIRE_FORMATS")
    environ = {k: v for k, v in os.environ.items() if not k.startswith(dropped)}
    environ |= {"PYTHONPATH": str(_ROOT), "TMPDIR": str(temporary)}
    environ |= {"GITHUB_ACTIONS": "true", "PYTEST_XDIST_WORKER": "gw0"}

    result = run_script(
        [sys.executable, "-m", "pytest", "-n", str(processes), "-c", os.devnull]
        + [f"--basetemp={temporary / 'nested'}", "--strict-markers"]
        + ["--rootdir", str(tmp_path), str(tmp_path)],
        env=environ,
        cwd=tmp_path,
        timeout=60,
    )

    assert_that(result.stdout).contains("9 passed, 4 skipped", "every webp test")
    assert_that(result.stdout).does_not_contain("every heic test")
    assert_that(result.returncode).is_equal_to(1)
    assert_that((tmp_path / "generated.txt").read_text()).is_equal_to("once ")
    assert_that(kept.read_text()).is_equal_to("mine")
    assert_that(list(temporary.glob("winnow-pictures-*"))).is_empty()


def test_a_killed_writer_leaves_nothing_to_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Half a manifest is never used; the next process makes the pictures again.

    Args:
        tmp_path: Holds the shared folder.
        monkeypatch: Replaces the generator.
    """
    manifests = ['{"sources": [', _EMPTY]

    def generate(directory: Path, **_: object) -> None:
        text = manifests.pop(0)
        (directory / "manifest.json").write_text(text)
        if text != _EMPTY:
            raise KeyboardInterrupt

    monkeypatch.setattr(relationship_support, "generate_relationship_cases", generate)

    with pytest.raises(KeyboardInterrupt):
        relationship_support.shared_cases(tmp_path / "shared")
    cases = relationship_support.shared_cases(tmp_path / "shared")
    again = relationship_support.shared_cases(tmp_path / "shared")

    assert_that(cases.manifest.cases).is_empty()
    assert_that(again).is_equal_to(cases)
