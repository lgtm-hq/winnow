"""Tests for the video metadata and frame extraction helpers.

FFmpeg and ffprobe are mocked so these tests run without the external binaries.
A single opt-in check exercises the real ffprobe path when it is installed.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from subprocess import (  # nosec B404 - test builds fake results; no process launched
    CompletedProcess,
    TimeoutExpired,
)

import pytest
from assertpy import assert_that

from winnow.exceptions import MediaError
from winnow.media import _ffprobe, _stream_probe, video
from winnow.media.video import (
    VideoProbe,
    VideoStatus,
    _parse_ffprobe_output,
    extract_frame,
    extract_video_metadata,
    ffprobe_available,
    read_video_tags,
)
from winnow.media.video import _parse_frame_rate as parse_frame_rate

_WHICH_TARGET = "winnow.media._ffprobe.shutil.which"
_RUN_TARGET = "winnow.media._ffprobe._capture"

_FFPROBE_JSON = json.dumps(
    {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "aac",
            },
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
                "bit_rate": "5000000",
                "duration": "12.5",
            },
        ],
        "format": {"duration": "12.5", "bit_rate": "5200000"},
    }
)


def _completed(
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> CompletedProcess[str]:
    """Build a fake completed process for mocking subprocess.run.

    Args:
        returncode: Simulated process exit code.
        stdout: Simulated standard output.
        stderr: Simulated standard error.

    Returns:
        A populated ``CompletedProcess`` instance.
    """
    return CompletedProcess(
        args=["ffprobe"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _use_binaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend ffprobe and ffmpeg are installed at a fixed path.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """

    def bounded(argv: list[str], **kwargs: object) -> _ffprobe.BoundedRun:
        try:
            result = _ffprobe._capture(argv, timeout=1)
        except TimeoutExpired:
            return _ffprobe.BoundedRun(-9, b"", b"", True, False)
        return _ffprobe.BoundedRun(
            result.returncode,
            result.stdout.encode(),
            result.stderr.encode(),
            False,
            False,
        )

    monkeypatch.setattr(_WHICH_TARGET, lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(video, "ffprobe_version", lambda _: "ffprobe version 9.0.2")
    monkeypatch.setattr(_stream_probe, "fd_protocol_supported", lambda _: False)
    monkeypatch.setattr(video, "run_bounded", bounded)


def test_extract_video_metadata_parses_ffprobe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ffprobe JSON is parsed into structured video metadata."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    monkeypatch.setattr(_RUN_TARGET, lambda *a, **k: _completed(stdout=_FFPROBE_JSON))

    metadata = extract_video_metadata(video)

    assert_that(metadata.width).is_equal_to(1920)
    assert_that(metadata.height).is_equal_to(1080)
    assert_that(metadata.codec).is_equal_to("h264")
    assert_that(metadata.duration_seconds).is_equal_to(12.5)
    assert_that(metadata.bitrate).is_equal_to(5000000)
    assert_that(metadata.frame_rate).is_close_to(29.97, 0.01)


def test_extract_video_metadata_degrades_without_ffprobe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ffprobe yields empty metadata instead of raising."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(_WHICH_TARGET, lambda name: None)

    metadata = extract_video_metadata(video)

    assert_that(metadata.width).is_none()
    assert_that(metadata.codec).is_none()
    assert_that(metadata.duration_seconds).is_none()


def test_extract_video_metadata_missing_file() -> None:
    """A missing video path raises MediaError."""
    with pytest.raises(MediaError):
        extract_video_metadata(Path("/nonexistent/clip.mp4"))


def test_extract_video_metadata_ffprobe_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-zero ffprobe exit raises MediaError."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    monkeypatch.setattr(
        _RUN_TARGET,
        lambda *a, **k: _completed(returncode=1, stderr="boom"),
    )

    with pytest.raises(MediaError):
        extract_video_metadata(video)


def test_extract_video_metadata_invalid_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undecodable ffprobe output raises MediaError."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    monkeypatch.setattr(_RUN_TARGET, lambda *a, **k: _completed(stdout="not json"))

    with pytest.raises(MediaError):
        extract_video_metadata(video)


def test_extract_video_metadata_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subprocess timeout is surfaced as MediaError."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)

    def _raise_timeout(*args: object, **kwargs: object) -> None:
        raise TimeoutExpired(cmd="ffprobe", timeout=1.0)

    monkeypatch.setattr(_RUN_TARGET, _raise_timeout)

    with pytest.raises(MediaError):
        extract_video_metadata(video)


@pytest.mark.parametrize(
    ("frame_rate", "expected"),
    [
        ("30000/1001", 29.97),
        ("25/1", 25.0),
    ],
    ids=["ntsc", "pal"],
)
def test_frame_rate_parsing_valid(frame_rate: str, expected: float) -> None:
    """Valid frame-rate fractions convert to frames per second."""
    result = parse_frame_rate(frame_rate)

    assert_that(result).is_close_to(expected, 0.01)


@pytest.mark.parametrize(
    "frame_rate",
    ["0/0", "not-a-rate", "", "30"],
    ids=["degenerate", "garbage", "empty", "no_slash"],
)
def test_frame_rate_parsing_invalid(frame_rate: str) -> None:
    """Degenerate or malformed frame-rate values return None."""
    assert_that(parse_frame_rate(frame_rate)).is_none()


def test_extract_frame_writes_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame extraction writes and returns the destination path."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    destination = tmp_path / "frames" / "frame.png"
    _use_binaries(monkeypatch)

    def _fake_run(argv: list[str], **kwargs: object) -> CompletedProcess[str]:
        Path(argv[-1]).write_bytes(b"image")
        return _completed()

    monkeypatch.setattr(_RUN_TARGET, _fake_run)

    result = extract_frame(video, destination, timestamp_seconds=1.0)

    assert_that(result).is_equal_to(destination)
    assert_that(destination.is_file()).is_true()


def test_extract_frame_rejects_negative_timestamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A negative timestamp raises MediaError before invoking ffmpeg."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)

    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("ffmpeg should not be invoked")

    monkeypatch.setattr(_RUN_TARGET, _fail)

    with pytest.raises(MediaError):
        extract_frame(video, tmp_path / "frame.png", timestamp_seconds=-1.0)


def test_extract_frame_requires_ffmpeg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame extraction raises MediaError when ffmpeg is absent."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr(_WHICH_TARGET, lambda name: None)

    with pytest.raises(MediaError):
        extract_frame(video, tmp_path / "frame.png")


def test_extract_frame_missing_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frame extraction raises MediaError when the source is missing."""
    _use_binaries(monkeypatch)

    with pytest.raises(MediaError):
        extract_frame(tmp_path / "missing.mp4", tmp_path / "frame.png")


def test_extract_frame_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed ffmpeg run raises MediaError."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    monkeypatch.setattr(
        _RUN_TARGET,
        lambda *a, **k: _completed(returncode=1, stderr="boom"),
    )

    with pytest.raises(MediaError):
        extract_frame(video, tmp_path / "frame.png")


def test_run_handles_launch_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch OSError from subprocess is surfaced as MediaError."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)

    def _raise_os_error(*args: object, **kwargs: object) -> None:
        raise OSError("cannot exec")

    monkeypatch.setattr(_RUN_TARGET, _raise_os_error)

    with pytest.raises(MediaError):
        extract_video_metadata(video)


@pytest.mark.skipif(not ffprobe_available(), reason="ffprobe not installed")
def test_extract_video_metadata_real_ffprobe(fixtures_dir: Path) -> None:
    """The real ffprobe binary probes the committed MP4 fixture."""
    metadata = extract_video_metadata(fixtures_dir / "sample.mp4")

    assert_that(metadata.width).is_equal_to(64)
    assert_that(metadata.height).is_equal_to(48)
    assert_that(metadata.codec).is_equal_to("h264")
    assert_that(metadata.frame_rate).is_equal_to(10.0)


def test_extract_frame_wraps_mkdir_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mkdir failures become MediaError, not raw OSError."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    destination = tmp_path / "nested" / "frame.png"
    monkeypatch.setattr(_WHICH_TARGET, lambda _: "/usr/bin/ffmpeg")

    original_mkdir = Path.mkdir

    def boom(
        self: Path,
        mode: int = 0o777,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        if self == destination.parent:
            raise OSError("permission denied")
        original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", boom)
    with pytest.raises(MediaError, match="destination directory"):
        extract_frame(video, destination, timestamp_seconds=0.0)


def test_extract_video_metadata_falls_back_past_na_stream_values() -> None:
    """ffprobe "N/A" stream values fall back to container-level fields."""
    payload = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1280,
                    "height": 720,
                    "duration": "N/A",
                    "bit_rate": "N/A",
                    "avg_frame_rate": "30/1",
                },
            ],
            "format": {"duration": "12.5", "bit_rate": "800000"},
        },
    )

    data = json.loads(payload)
    metadata = _parse_ffprobe_output(
        VideoProbe(
            VideoStatus.OK, format=data["format"], streams=tuple(data["streams"])
        )
    )

    assert_that(metadata.duration_seconds).is_equal_to(12.5)
    assert_that(metadata.bitrate).is_equal_to(800000)


@pytest.mark.parametrize(
    ("format_block", "expected"),
    [
        (
            {"tags": {"creation_time": "2024-03-01T12:34:56.000000Z"}},
            datetime(2024, 3, 1, 12, 34, 56, tzinfo=UTC),
        ),
        ({"tags": {"encoder": "Lavf60"}}, None),
        ({}, None),
        ({"tags": {"creation_time": "not-a-date"}}, None),
        ({"tags": "unexpected"}, None),
    ],
    ids=[
        "creation_time_utc",
        "tags_without_creation_time",
        "no_tags_block",
        "unparseable_creation_time",
        "tags_not_a_mapping",
    ],
)
def test_parse_ffprobe_output_captured_at(
    format_block: dict[str, object],
    expected: datetime | None,
) -> None:
    """format.tags.creation_time populates captured_at when parseable."""
    metadata = _parse_ffprobe_output(VideoProbe(VideoStatus.OK, format=format_block))

    assert_that(metadata.captured_at).is_equal_to(expected)


def test_read_video_tags_lowercases_format_tags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Container tags are returned with lower-cased keys and string values."""
    video = tmp_path / "clip.mov"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    payload = json.dumps(
        {
            "streams": [],
            "format": {
                "tags": {
                    "com.apple.quicktime.content.identifier": "ABC-123",
                    "Major_Brand": "qt  ",
                    "minor_version": 512,
                },
            },
        },
    )
    monkeypatch.setattr(_RUN_TARGET, lambda *a, **k: _completed(stdout=payload))

    tags = read_video_tags(video)

    assert_that(tags).is_equal_to(
        {
            "com.apple.quicktime.content.identifier": "ABC-123",
            "major_brand": "qt  ",
            "minor_version": "512",
        },
    )


def test_read_video_tags_uses_one_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tag probe asks for both sections in one bounded run."""
    video = tmp_path / "clip.mov"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> CompletedProcess[str]:
        seen.append(argv)
        return _completed(stdout=json.dumps({"format": {}}))

    monkeypatch.setattr(_RUN_TARGET, fake_run)

    read_video_tags(video)

    assert_that(seen).is_length(1)
    assert_that(seen[0]).contains("-show_format")
    assert_that(seen[0]).contains("-show_streams")


def test_read_video_tags_empty_without_ffprobe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ffprobe yields an empty mapping instead of raising."""
    video = tmp_path / "clip.mov"
    video.write_bytes(b"fake")
    monkeypatch.setattr(_WHICH_TARGET, lambda name: None)

    assert_that(read_video_tags(video)).is_equal_to({})


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (1, ""),
        (0, "not json"),
        (0, json.dumps({"format": {}})),
        (0, json.dumps({"format": {"tags": "bogus"}})),
        (0, json.dumps([])),
    ],
    ids=["nonzero_exit", "bad_json", "no_tags", "tags_not_mapping", "not_object"],
)
def test_read_video_tags_degrades_on_unusable_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
) -> None:
    """Failures and tag-less output degrade to an empty mapping."""
    video = tmp_path / "clip.mov"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)
    monkeypatch.setattr(
        _RUN_TARGET,
        lambda *a, **k: _completed(returncode=returncode, stdout=stdout),
    )

    assert_that(read_video_tags(video)).is_equal_to({})


@pytest.mark.parametrize(
    "error",
    [TimeoutExpired(cmd="ffprobe", timeout=1), OSError("cannot launch")],
    ids=["timeout", "launch_failure"],
)
def test_read_video_tags_degrades_when_probe_cannot_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    """A probe that times out or cannot start yields no tags instead of raising."""
    video = tmp_path / "clip.mov"
    video.write_bytes(b"fake")
    _use_binaries(monkeypatch)

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(_RUN_TARGET, _raise)

    assert_that(read_video_tags(video)).is_equal_to({})


def test_read_video_tags_missing_file() -> None:
    """A missing video path raises MediaError."""
    with pytest.raises(MediaError):
        read_video_tags(Path("/nonexistent/clip.mov"))


def test_relative_dash_paths_are_passed_absolute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file named -x.mp4 reaches FFmpeg as an absolute path, never an option."""
    (tmp_path / "-x.mp4").write_bytes(b"fake")
    monkeypatch.chdir(tmp_path)
    _use_binaries(monkeypatch)
    monkeypatch.setattr(_stream_probe, "_DESCRIPTOR_DIR", tmp_path / "no-dev-fd")
    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> CompletedProcess[str]:
        seen.append(argv)
        if argv[-1].startswith("file:"):
            assert_that(Path(argv[-1][5:]).resolve()).is_equal_to(
                Path("-x.mp4").resolve()
            )
        if argv[-1].endswith(".png"):
            Path(argv[-1]).write_bytes(b"image")
        return _completed(stdout=_FFPROBE_JSON)

    monkeypatch.setattr(_RUN_TARGET, fake_run)

    extract_video_metadata(Path("-x.mp4"))
    read_video_tags(Path("-x.mp4"))
    extract_frame(Path("-x.mp4"), Path("-frame.png"))

    probe, tags, frame = seen
    for args in (probe, tags):
        assert_that(args[-1]).starts_with("file:/").ends_with("/input")
    assert_that(frame[frame.index("-i") + 1]).ends_with("/-x.mp4")
    assert_that(Path(frame[-1]).is_absolute()).is_true()
    for argv in seen:
        assert_that(argv).does_not_contain("-x.mp4")
