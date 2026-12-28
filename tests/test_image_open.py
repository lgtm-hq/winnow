"""Every image is opened through ``winnow._image_open`` (#540)."""

from __future__ import annotations

import io
import json
import os
import re
import struct
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import Image, ImageFile, features

from tests.script_runner import run_script
from winnow.classify._image import open_image
from winnow.dedup.sharpness import laplacian_sharpness
from winnow.exceptions import HashError, MediaError, WinnowError
from winnow.hash import ImageHasher, hash_media_files
from winnow.media import (
    extract_image_metadata,
    generate_thumbnail,
    read_c2pa_manifest,
)
from winnow.models.media import MediaFile, MediaType

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FIXTURES = _REPO_ROOT / "tests" / "media" / "fixtures"
_PIXEL_LIMIT = 40
"""Pillow refuses an image over twice this: 10x10 is refused, 6x6 is not."""


def _thumbnail(path: Path) -> object:
    """Write a thumbnail next to an image.

    Args:
        path: The image.

    Returns:
        The path written.
    """
    return generate_thumbnail(path, path.with_name("thumbnail.png"))


def _open_for_classifying(path: Path) -> object:
    """Open an image the way the classifiers do.

    Args:
        path: The image.

    Returns:
        Its size.
    """
    with open_image(path) as image:
        return image.size


def _hash(path: Path) -> object:
    """Hash an image file.

    Args:
        path: The image.

    Returns:
        Its perceptual hash.
    """
    return ImageHasher().hash_file(path)


def _write_oversized_icon(path: Path) -> None:
    """Write an ICNS whose 16x16 entry holds a 32x32 PNG.

    Pillow only finds the real size, and refuses it, when it decodes the pixels.

    Args:
        path: The file to write.
    """
    png = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(png, format="PNG")
    entry = b"icp4" + struct.pack(">I", 8 + png.tell()) + png.getvalue()
    path.write_bytes(b"icns" + struct.pack(">I", 8 + len(entry)) + entry)


def _run_python(code: str, *, cwd: Path) -> list[object]:
    """Run code in a fresh interpreter.

    Args:
        code: Python source that prints one JSON list.
        cwd: Working directory.

    Returns:
        The decoded list.
    """
    result = run_script(
        [sys.executable, "-c", code, str(_FIXTURES)],
        env=os.environ,
        cwd=cwd,
        timeout=60,
        check=True,
    )
    decoded: list[object] = json.loads(result.stdout)
    return decoded


def _check_documented_failure(
    entry_point: Callable[[Path], object],
    path: Path,
    expected: type[WinnowError] | None,
) -> None:
    """Assert that an entry point fails on an image the way it documents.

    Args:
        entry_point: The function under test.
        path: An image over the pixel limit.
        expected: The error it raises, or ``None`` when it returns ``None``.
    """
    if expected is None:
        assert_that(entry_point(path)).is_none()
        return
    with pytest.raises(expected) as caught:
        entry_point(path)
    assert_that(str(caught.value.__cause__)).contains("over the pixel limit")


@pytest.mark.parametrize(
    ("entry_point", "expected"),
    [
        (extract_image_metadata, MediaError),
        (_thumbnail, MediaError),
        (_hash, HashError),
        (_open_for_classifying, MediaError),
        (laplacian_sharpness, None),
        (read_c2pa_manifest, None),
    ],
    ids=["metadata", "thumbnail", "hash", "classify", "sharpness", "c2pa"],
)
def test_oversized_image_is_a_documented_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: Callable[[Path], object],
    expected: type[WinnowError] | None,
) -> None:
    """An image over Pillow's limit gives each caller's own documented result."""
    # The C2PA reader picks its JPEG path by suffix; Pillow goes by content.
    path = tmp_path / "large.jpg"
    Image.new("RGB", (10, 10), "red").save(path, format="PNG")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", _PIXEL_LIMIT)

    _check_documented_failure(entry_point, path, expected)


@pytest.mark.parametrize(
    ("entry_point", "expected"),
    [
        (_thumbnail, MediaError),
        (_hash, HashError),
        (_open_for_classifying, MediaError),
        (laplacian_sharpness, None),
    ],
    ids=["thumbnail", "hash", "classify", "sharpness"],
)
def test_image_found_oversized_while_decoding_is_a_documented_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: Callable[[Path], object],
    expected: type[WinnowError] | None,
) -> None:
    """The limit is also handled when only decoding the pixels reaches it."""
    path = tmp_path / "large.icns"
    _write_oversized_icon(path)
    # Pillow refuses twice this: more than 16x16 pixels, fewer than 32x32.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 300)
    with Image.open(path) as image:
        assert_that(image.size).is_equal_to((16, 16))

    _check_documented_failure(entry_point, path, expected)


def test_batch_continues_after_an_oversized_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One oversized image is one failed file; the others are hashed."""
    sizes = {"a.png": 6, "large.png": 10, "z.png": 6}
    files = []
    for name, side in sizes.items():
        path = tmp_path / name
        Image.new("RGB", (side, side), "red").save(path)
        files.append(
            MediaFile(
                path=path,
                media_type=MediaType.IMAGE,
                creation_date=datetime(2024, 1, 1, tzinfo=UTC),
                extension=".png",
                size_bytes=path.stat().st_size,
            ),
        )
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", _PIXEL_LIMIT)

    result = hash_media_files(files, hashers={MediaType.IMAGE: ImageHasher()})

    hashed = [item.media.path.name for item in result.hashed]
    assert_that(hashed).is_equal_to(["a.png", "z.png"])
    assert_that([item.path.name for item in result.failures]).is_equal_to(["large.png"])


def test_heic_is_hashed_in_a_fresh_interpreter(tmp_path: Path) -> None:
    """HEIC support does not depend on what was imported first."""
    code = """
import json, sys
from pathlib import Path
from winnow.dedup.sharpness import laplacian_sharpness
from winnow.hash.image_hasher import ImageHasher
path = Path(sys.argv[1]) / "sample.heic"
sharpness = laplacian_sharpness(path)
digest = ImageHasher().hash_file(path).digest
print(json.dumps([sharpness, digest, "winnow.media.image" in sys.modules]))
"""

    sharpness, digest, media_imported = _run_python(code, cwd=tmp_path)

    assert_that(sharpness).is_instance_of(float)
    assert_that(digest).is_length(16)
    assert_that(media_imported).is_false()


def test_importing_winnow_does_not_import_the_heif_decoder(tmp_path: Path) -> None:
    """The HEIF decoder is loaded by the first image, not by an import."""
    code = """
import json, sys
import winnow.classify, winnow.cli, winnow.dedup, winnow.hash, winnow.media
import winnow.media.readers.exif
before = "pillow_heif" in sys.modules
print(json.dumps([before, winnow.media.heif_supported()]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to([False, True])


@pytest.mark.parametrize(
    "module",
    ["pillow_heif", "_pillow_heif"],
    ids=["missing", "broken"],
)
def test_without_a_working_heif_decoder_only_heic_fails(
    tmp_path: Path,
    module: str,
) -> None:
    """A HEIC is a failed file then, and other images are still hashed.

    Args:
        tmp_path: Working directory.
        module: What cannot be imported: the package or its compiled part.
    """
    code = f"""
import json, sys
from pathlib import Path
sys.modules["{module}"] = None
from winnow.exceptions import HashError
from winnow.hash import ImageHasher
from winnow.media import heif_supported
found = []
for name in ("sample.heic", "sample.png", "sample.tiff"):
    try:
        found.append(len(ImageHasher().hash_file(Path(sys.argv[1]) / name).digest))
    except HashError:
        found.append("HashError")
from PIL import Image
print(json.dumps([*found, heif_supported(), "HEIF" in Image.OPEN]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to(
        ["HashError", 16, 16, False, False],
    )


@pytest.mark.parametrize(
    "error",
    [OSError("full"), ValueError("bad"), Image.DecompressionBombError("mine")],
    ids=["os", "value", "bomb"],
)
def test_an_exception_from_the_caller_passes_through_unchanged(
    error: Exception,
) -> None:
    """Only opening and decoding are translated, not the caller's own errors."""
    with (
        pytest.raises(type(error)) as caught,
        open_image(_FIXTURES / "sample.png"),
    ):
        raise error

    assert_that(caught.value).is_same_as(error)


def test_only_the_opener_calls_image_open() -> None:
    """No other module in ``winnow/`` opens images on its own."""
    opening = re.compile(r"\bImage\.open\b|from PIL\.Image import")
    package = _REPO_ROOT / "winnow"

    found = [
        path.relative_to(package).as_posix()
        for path in sorted(package.rglob("*.py"))
        if opening.search(path.read_text(encoding="utf-8"))
    ]

    assert_that(found).is_equal_to(["_image_open.py"])


def test_threads_that_open_the_first_heic_together_all_succeed(tmp_path: Path) -> None:
    """Whichever thread registers the decoder, none opens a HEIC too early."""
    code = """
import json, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from winnow.hash import ImageHasher
path, start = Path(sys.argv[1]) / "sample.heic", threading.Barrier(8)
def first():
    start.wait()
    return ImageHasher().hash_file(path).digest
with ThreadPoolExecutor(8) as pool:
    found = {job.result() for job in [pool.submit(first) for _ in range(8)]}
print(json.dumps([len(found)]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to([1])


def test_a_log_sink_may_ask_for_heif_support(tmp_path: Path) -> None:
    """Reporting the missing decoder, once, holds nothing the sink needs."""
    code = """
import json, sys
sys.modules["pillow_heif"] = None
from loguru import logger
from winnow.media import heif_supported
found = []
logger.remove()
logger.add(lambda message: found.append(heif_supported()), catch=False)
print(json.dumps([heif_supported(), heif_supported(), found]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to([False, False, [False]])


@pytest.mark.parametrize(
    ("entry_point", "expected"),
    [
        (extract_image_metadata, MediaError),
        (_thumbnail, MediaError),
        (_hash, HashError),
        (_open_for_classifying, MediaError),
        (laplacian_sharpness, None),
        (read_c2pa_manifest, None),
    ],
    ids=["metadata", "thumbnail", "hash", "classify", "sharpness", "c2pa"],
)
@pytest.mark.parametrize("error", [RuntimeError, EOFError, SyntaxError])
def test_a_failing_decoder_is_a_documented_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: Callable[[Path], object],
    expected: type[WinnowError] | None,
    error: type[Exception],
) -> None:
    """Whatever type a decoder raises, only that file fails."""
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (6, 6), "red").save(path)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error("decoder failed")

    monkeypatch.setattr(Image, "open", fail)

    if expected is None:
        assert_that(entry_point(path)).is_none()
        return
    with pytest.raises(expected):
        entry_point(path)


@pytest.mark.parametrize("ask_first", [False, True])
def test_the_heif_decoder_leaves_an_avif_to_pillow(
    tmp_path: Path,
    ask_first: bool,
) -> None:
    """An AVIF may start with the general brand that HEIC files also use.

    Args:
        tmp_path: Working directory.
        ask_first: Whether HEIF support is asked for before any image is opened.
    """
    if not features.check("avif"):
        pytest.skip("Pillow was built without AVIF")
    path = tmp_path / "photo.avif"
    Image.new("RGB", (64, 64), "red").save(path)
    data = path.read_bytes()
    assert_that(data[16 : struct.unpack(">I", data[:4])[0]]).contains(b"avif")
    path.write_bytes(data[:8] + b"mif1" + data[12:])
    code = f"""
import json
from winnow.hash import ImageHasher
if {ask_first}:
    from winnow.media import heif_supported
    heif_supported()
print(json.dumps([len(ImageHasher().hash_file({str(path)!r}).digest)]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to([16])


@pytest.mark.parametrize(
    "entry_point",
    [_thumbnail, _hash, _open_for_classifying, laplacian_sharpness],
    ids=["thumbnail", "hash", "classify", "sharpness"],
)
def test_running_out_of_memory_is_not_a_failed_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: Callable[[Path], object],
) -> None:
    """Otherwise the sharper of two images could be dropped for no fault of its own."""
    path = tmp_path / "photo.png"
    Image.new("RGB", (6, 6), "red").save(path)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise MemoryError

    monkeypatch.setattr(ImageFile.ImageFile, "load", fail)

    with pytest.raises(MemoryError):
        entry_point(path)


def test_common_formats_are_asked_before_rare_ones(tmp_path: Path) -> None:
    """Loading the HEIF decoder does not put rare parsers before JPEG."""
    pytest.importorskip("pillow_heif")
    code = """
import json
from winnow._image_open import register_heif_decoder
assert register_heif_decoder()
from PIL import Image
print(json.dumps([Image.ID.index("JPEG") < Image.ID.index("IM"), Image.ID[-1]]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to([True, "HEIF"])


def test_running_out_of_memory_once_does_not_disable_heic(tmp_path: Path) -> None:
    """A failure that is not the decoder's own is not remembered."""
    code = """
import json, sys
from pathlib import Path
from PIL import Image
from winnow.hash import ImageHasher
path, init = Path(sys.argv[1]) / "sample.heic", Image.init
def fail():
    raise MemoryError
Image.init = fail
try:
    ImageHasher().hash_file(path)
except MemoryError:
    Image.init = init
print(json.dumps([len(ImageHasher().hash_file(path).digest)]))
"""

    assert_that(_run_python(code, cwd=tmp_path)).is_equal_to([16])


def test_a_heif_decoder_that_fails_on_use_only_fails_heic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decoder that loads but cannot decode does not stop the next image."""
    options = pytest.importorskip("pillow_heif").options
    monkeypatch.setitem(options.PREFERRED_DECODER, "HEIF", "nonexistent")

    with pytest.raises(HashError):
        _hash(_FIXTURES / "sample.heic")
    assert_that(_hash(_FIXTURES / "sample.png")).is_not_none()


def test_a_heic_cut_short_is_a_documented_failure(tmp_path: Path) -> None:
    """The decoder reports damage as a ``ValueError``; classifying maps it."""
    path = tmp_path / "cut.heic"
    path.write_bytes((_FIXTURES / "sample.heic").read_bytes()[:-1])

    with pytest.raises(MediaError):
        _open_for_classifying(path)
