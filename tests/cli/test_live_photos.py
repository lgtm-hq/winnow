"""Tests for the ``winnow live-photos`` command."""

from __future__ import annotations

import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that
from click.testing import CliRunner
from PIL import Image

from winnow.classify import LivePhotoPair, LivePhotoScan
from winnow.cli import main
from winnow.config.defaults import CONFIG_DIR_ENVVAR
from winnow.fs.walk import WalkPolicy

# ``winnow.cli.live_photos`` names the Click command on the package, so the
# module must be fetched explicitly to patch its ``detect_live_photos`` binding.
_MODULE = import_module("winnow.cli.live_photos")
# Short fake root so table cells are not folded across lines in assertions.
_ROOT = Path("lib")


def _scan(root: Path) -> LivePhotoScan:
    """Build a canned scan with one verified pair, one unverified, and orphans.

    Args:
        root: Directory the fake paths live under.

    Returns:
        A :class:`LivePhotoScan` with deterministic content.
    """
    return LivePhotoScan(
        pairs=(
            LivePhotoPair(
                still=root / "IMG_0001.HEIC",
                video=root / "IMG_0001.MOV",
                content_identifier="ABC-123",
                verified=True,
            ),
            LivePhotoPair(
                still=root / "IMG_0002.JPG",
                video=root / "IMG_0002.MOV",
                content_identifier=None,
                verified=False,
            ),
        ),
        unpaired_stills=(root / "lonely.jpg",),
        unpaired_videos=(root / "orphan.mov",),
    )


@pytest.fixture(autouse=True)
def _no_user_config(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the host's own configuration out of every test here."""
    empty = tmp_path_factory.mktemp("cfg")
    for name in [n for n in os.environ if n.startswith("WINNOW_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv(CONFIG_DIR_ENVVAR, str(empty))
    monkeypatch.chdir(empty)


@pytest.fixture
def stub_detect(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Monkeypatch ``detect_live_photos`` and record the arguments it receives.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        A dictionary populated with the ``directory`` and ``recursive`` values
        the command forwards to the detector.
    """
    calls: dict[str, object] = {}

    def fake_detect(
        directory: Path,
        *,
        recursive: bool = True,
        policy: WalkPolicy | None = None,
    ) -> LivePhotoScan:
        """Record the call and return the canned scan.

        Args:
            directory: Directory the command asked to scan.
            recursive: Recursion flag the command forwarded.
            policy: Walk policy built from configuration.

        Returns:
            The canned scan rooted at ``_ROOT``.
        """
        calls["directory"] = directory
        calls["recursive"] = recursive
        calls["policy"] = policy
        return _scan(_ROOT)

    monkeypatch.setattr(_MODULE, "detect_live_photos", fake_detect)
    return calls


def test_help_lists_options() -> None:
    """``live-photos --help`` exits 0 and lists the documented options."""
    result = CliRunner().invoke(main, ["live-photos", "--help"])

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(result.output).contains("--unpaired", "--recursive", "--format")
    assert_that(result.output).contains("--config")


def test_table_output_lists_pairs(
    tmp_path: Path,
    stub_detect: dict[str, object],
) -> None:
    """The default table contains both paths of each pair."""
    result = CliRunner().invoke(main, ["--no-color", "live-photos", str(tmp_path)])

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(result.output).contains("IMG_0001.HEIC", "IMG_0001.MOV", "ABC-123")
    assert_that(result.output).contains("IMG_0002.JPG", "IMG_0002.MOV")
    assert_that(result.output).does_not_contain("lonely.jpg")
    assert_that(stub_detect["directory"]).is_equal_to(tmp_path)
    assert_that(stub_detect["recursive"]).is_true()


def test_no_recursive_is_forwarded(
    tmp_path: Path,
    stub_detect: dict[str, object],
) -> None:
    """``--no-recursive`` is passed through to the detector."""
    result = CliRunner().invoke(
        main,
        ["live-photos", "--no-recursive", str(tmp_path)],
    )

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(stub_detect["recursive"]).is_false()


def test_unpaired_lists_orphans(
    tmp_path: Path,
    stub_detect: dict[str, object],
) -> None:
    """``--unpaired`` lists orphans with their kind instead of pairs."""
    result = CliRunner().invoke(
        main,
        ["--no-color", "live-photos", "--unpaired", str(tmp_path)],
    )

    assert_that(result.exit_code).is_equal_to(0)
    assert_that(result.output).contains("lonely.jpg", "orphan.mov", "still", "video")
    assert_that(result.output).does_not_contain("IMG_0001.HEIC")


def test_json_output_round_trips_scan(
    tmp_path: Path,
    stub_detect: dict[str, object],
) -> None:
    """``--format json`` emits the scan as JSON with string paths."""
    result = CliRunner().invoke(
        main,
        ["live-photos", "--format", "json", str(tmp_path)],
    )

    assert_that(result.exit_code).is_equal_to(0)
    payload = json.loads(result.output)
    assert_that(payload["pairs"]).is_length(2)
    assert_that(payload["pairs"][0]).is_equal_to(
        {
            "still": str(_ROOT / "IMG_0001.HEIC"),
            "video": str(_ROOT / "IMG_0001.MOV"),
            "content_identifier": "ABC-123",
            "verified": True,
        },
    )
    assert_that(payload["pairs"][1]["verified"]).is_false()
    assert_that(payload["unpaired_stills"]).is_equal_to([str(_ROOT / "lonely.jpg")])
    assert_that(payload["unpaired_videos"]).is_equal_to([str(_ROOT / "orphan.mov")])


@pytest.mark.parametrize("output_format", ["csv", "markdown"])
def test_unsupported_format_is_usage_error(
    tmp_path: Path,
    stub_detect: dict[str, object],
    output_format: str,
) -> None:
    """Formats other than table and json exit 2 without scanning."""
    result = CliRunner().invoke(
        main,
        ["live-photos", "--format", output_format, str(tmp_path)],
    )

    assert_that(result.exit_code).is_equal_to(2)
    assert_that(result.output).contains("format not supported by live-photos")
    assert_that(stub_detect).is_empty()


def test_missing_directory_is_usage_error(tmp_path: Path) -> None:
    """A non-existent DIRECTORY is rejected by Click with exit code 2."""
    result = CliRunner().invoke(main, ["live-photos", str(tmp_path / "nope")])

    assert_that(result.exit_code).is_equal_to(2)


# --- Shared walk, config, link policies and unreadable reporting (#601) ------


def _jpg(path: Path) -> Path:
    """Write a small JPEG to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8)).save(path, format="JPEG")
    return path


def test_cli_reports_unreadable_directory_and_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlistable subdirectories exit 0 and report incomplete coverage."""
    cfg, lib, runner = tmp_path / "w.toml", tmp_path / "lib", CliRunner()
    cfg.write_text("")
    keep, locked = _jpg(lib / "keep.jpg"), lib / "locked"
    _jpg(locked / "in.jpg")
    real_scandir = os.scandir

    def fake_scandir(d: Any) -> Any:
        if Path(d) == locked:
            raise PermissionError(13, "Permission denied", str(d))
        return real_scandir(d)

    monkeypatch.setattr(os, "scandir", fake_scandir)
    cmd = ["--no-color", "live-photos", str(lib), "--config", str(cfg)]
    table = runner.invoke(main, cmd, env={"COLUMNS": "200"})
    js = runner.invoke(main, [*cmd, "-f", "json"])
    assert_that(table.exit_code).is_equal_to(0)
    assert_that(table.output).contains(
        "Unreadable directories", "incomplete:", str(locked)
    )
    p = json.loads(js.output)
    assert_that((js.exit_code, p["complete"], p["unpaired_stills"])).is_equal_to(
        (0, False, [str(keep)]),
    )
    assert_that(p["unreadable_directory_examples"]).is_equal_to([str(locked)])


@pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="chmod 000 has no effect on Windows",
)
@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses directory permissions",
)
def test_cli_reports_unreadable_root(tmp_path: Path) -> None:
    """A mode-000 root exits 0 and reports incomplete coverage."""
    cfg, root, runner = tmp_path / "w.toml", tmp_path / "root_locked", CliRunner()
    cfg.write_text("")
    _jpg(root / "in.jpg")
    root.chmod(0)
    try:
        res = runner.invoke(
            main, ["live-photos", str(root), "-f", "json", "--config", str(cfg)]
        )
    finally:
        root.chmod(0o700)
    assert_that(res.exit_code).is_equal_to(0)
    assert_that(json.loads(res.output)["unreadable_directory_examples"]).is_equal_to(
        [str(root)]
    )


@pytest.mark.parametrize(
    ("policy", "expected_count", "expected_complete", "expected_refused"),
    [("skip", 1, True, 0), ("follow", 2, True, 0), ("error", 1, False, 2)],
)
def test_cli_honours_config_excludes_and_symlink_policy(
    tmp_path: Path,
    policy: str,
    expected_count: int,
    expected_complete: bool,
    expected_refused: int,
) -> None:
    """``--config`` applies exclude patterns and each symlink policy like ``stats``."""
    lib, cfg, runner = tmp_path / "lib", tmp_path / "w.toml", CliRunner()
    keep = _jpg(lib / "keep.jpg")
    _jpg(lib / "draft_1.jpg")
    (lib / "out.jpg").symlink_to(_jpg(tmp_path / "out" / "o.jpg"))
    (lib / "in.jpg").symlink_to(_jpg(lib / ".secret" / "i.jpg"))
    follow = "true" if policy == "follow" else "false"
    cfg.write_text(
        f'symlink_policy = "{policy}"\nfollow_symlinks = {follow}\n'
        '[paths]\nexclude_patterns = ["draft_*"]\n',
    )
    cmd = ["--no-color", "live-photos", str(lib), "--config", str(cfg)]
    res = runner.invoke(main, [*cmd, "-f", "json"])
    p = json.loads(res.output)
    assert_that(res.exit_code).is_equal_to(0)
    assert_that(p["unpaired_stills"]).is_length(expected_count).contains(str(keep))
    assert_that((p["complete"], p["refused_link_count"])).is_equal_to(
        (expected_complete, expected_refused),
    )
    if policy == "error":
        table = runner.invoke(main, cmd, env={"COLUMNS": "200"})
        assert_that(table.exit_code).is_equal_to(0)
        assert_that(table.output).contains(
            "Scan coverage", "symlink refused by symlink_policy: error"
        )
