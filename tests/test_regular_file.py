"""The opener that never waits for a pipe."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from assertpy import assert_that
from PIL import UnidentifiedImageError

from winnow._image_open import open_image_file
from winnow._regular_file import open_regular


def test_stream_is_named_after_its_file(tmp_path: Path) -> None:
    """Pillow hands the name of an EPS stream to Ghostscript."""
    path = tmp_path / "a"
    path.write_bytes(b"text")
    with open_regular(path) as stream:
        assert_that(stream.name).is_equal_to(str(path))
        assert_that(os.get_blocking(stream.fileno())).is_true()
        assert_that(stream.read()).is_equal_to(b"text")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_pipe_and_folder_are_refused_without_a_leak(tmp_path: Path) -> None:
    """Neither waits for a writer, and no descriptor stays open."""
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    opened: list[int] = []
    original = os.open

    def record(path: Path, flags: int) -> int:
        assert_that(flags & os.O_NONBLOCK).is_not_zero()
        opened.append(original(path, flags))
        return opened[-1]

    for path in (pipe, tmp_path):
        with patch.object(os, "open", record), pytest.raises(OSError, match=path.name):
            open_regular(path)
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(opened[-1])


def test_error_names_the_picture(tmp_path: Path) -> None:
    """The message tells which file is damaged, not which stream."""
    path = tmp_path / "damaged.png"
    path.write_bytes(b"no picture")
    with (
        pytest.raises(UnidentifiedImageError, match="damaged.png"),
        open_image_file(path, load=True),
    ):
        pass
