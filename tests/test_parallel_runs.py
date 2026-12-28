"""A test process that dies fails the run (#571)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.script_runner import run_script

_CONFTEST = Path(__file__).with_name("conftest.py")
_DIE = "    if os.environ.get('PYTEST_XDIST_WORKER') == 'gw0':\n        os._exit(17)\n"


@pytest.mark.parametrize(
    ("hook", "expected"),
    [(None, 0), ("pytest_collection", 1), ("pytest_sessionfinish", 1)],
    ids=["none", "loading", "ending"],
)
def test_a_dead_test_process_fails_the_run(
    tmp_path: Path,
    hook: str | None,
    expected: int,
) -> None:
    """The run fails although every test passed in another process.

    Args:
        tmp_path: Holds a small suite that uses this suite's settings.
        hook: Where the first process dies, if it does.
        expected: The exit code of the run.
    """
    (tmp_path / "conftest.py").write_text(_CONFTEST.read_text(encoding="utf-8"))
    dying = f"import os\ndef {hook}():\n{_DIE}" if hook else ""
    (tmp_path / "dying.py").write_text(dying)
    (tmp_path / "test_small.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('number', range(8))\n"
        "def test_passes(number): pass\n",
    )
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("PYTEST_", "COV_"))
    }

    result = run_script(
        [sys.executable, "-m", "pytest", "-p", "dying", "-n", "2", "-c", os.devnull]
        + ["--rootdir", str(tmp_path), str(tmp_path)],
        env=environment | {"PYTHONPATH": str(tmp_path)},
        cwd=tmp_path,
        timeout=60,
    )

    assert_that(result.stdout).contains("8 passed")
    assert_that(result.returncode).is_equal_to(expected)
    assert_that("a test process died" in result.stdout).is_equal_to(bool(expected))
