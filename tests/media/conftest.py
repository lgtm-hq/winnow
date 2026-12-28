"""Shared fixtures for media processor tests."""

from __future__ import annotations

import mimetypes
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from winnow.media import registry as registry_module

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the directory holding committed media fixtures.

    Returns:
        Absolute path to ``tests/media/fixtures``.
    """
    return FIXTURE_DIR


@pytest.fixture(scope="session")
def dated_images_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the EXIF-dated image fixtures at test time.

    Uses the same generator as ``generate_fixtures.py`` so the committed
    ``dated.*`` files and the test-time copies always agree.

    Returns:
        Directory containing ``dated.jpg`` and, when ``pillow-heif`` can
        encode on this platform, ``dated.heic``.
    """
    from tests.media.fixtures.generate_fixtures import write_dated_images

    directory = tmp_path_factory.mktemp("dated")
    write_dated_images(directory)
    return directory


@pytest.fixture
def host_mime_files(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., None]]:
    """Choose which MIME files the opt-in host table reads.

    The machine's own files differ between hosts, so a test names its own, or
    none for CPython's built-in table alone.

    Yields:
        A function taking the MIME files to read.
    """

    def use(*files: Path) -> None:
        monkeypatch.setattr(mimetypes, "knownfiles", [str(file) for file in files])
        monkeypatch.setattr(
            mimetypes.MimeTypes,
            "read_windows_registry",
            lambda _self, strict=True: None,
        )
        registry_module._host_mime_types.cache_clear()

    yield use
    registry_module._host_mime_types.cache_clear()
