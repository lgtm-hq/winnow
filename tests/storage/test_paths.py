"""Stored path classification and grouping."""

import os
from pathlib import Path
from unittest.mock import patch

from assertpy import assert_that

from winnow import storage
from winnow.storage import PathState, classify_paths


def test_classifier_stats_each_parent_once(tmp_path: Path) -> None:
    """Shared ancestors and files with two algorithms need one lookup each."""
    volume = tmp_path / "volume"
    album = volume / "album"
    a, b = str(album / "a"), str(album / "b")
    with patch("os.stat", wraps=os.stat) as lookup:
        locations = storage.unavailable_roots(paths=[a, a, b])
    expected = storage.UnavailableLocation(root=volume, row_count=3)
    assert_that(locations).is_equal_to([expected])
    # Coverage looks up the source files of winnow while it measures.
    source = str(Path(storage.__file__).parent)
    calls = [call.args[0] for call in lookup.call_args_list]
    calls = [path for path in calls if not str(path).startswith(source)]
    assert_that(calls).is_equal_to([a, str(album), str(volume), str(tmp_path), b])


def test_classifier_handles_unusual_paths(tmp_path: Path) -> None:
    """Keep odd names as they are and distrust broken links and ambiguous paths."""
    link, loop, file = tmp_path / "link", tmp_path / "loop", tmp_path / "file"
    link.symlink_to(tmp_path / "absent")
    loop.symlink_to(loop)
    file.touch()
    expected = {
        str(file): PathState.PRESENT,
        str(link): PathState.UNAVAILABLE,
        str(tmp_path / "café [1]\n?.jpg"): PathState.MISSING,
        str(loop): PathState.UNAVAILABLE,
        str(file / "child"): PathState.UNAVAILABLE,
        str(tmp_path / ("a" * 5000)): PathState.UNAVAILABLE,
        str(tmp_path / "bad\0name"): PathState.UNAVAILABLE,
        "relative.jpg": PathState.UNAVAILABLE,
    }
    assert_that(classify_paths(paths=expected)).is_equal_to(expected)


def test_classifier_requires_read_access(tmp_path: Path) -> None:
    """A successful directory stat alone cannot prove readability."""
    path = str(tmp_path / "a")
    with patch("os.access", return_value=False):
        state = classify_paths(paths=[path])[path]
    assert_that(state).is_equal_to(PathState.UNAVAILABLE)
