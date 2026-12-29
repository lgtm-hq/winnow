"""Video metadata extraction and frame capture via FFmpeg.

FFmpeg and ffprobe are external binaries started through
:mod:`winnow.media._ffprobe` with a fixed argument vector (never
``shell=True``). Files reach the tools by descriptor or absolute path so a name that
starts with ``-`` is never read as an option. When the binaries are absent,
metadata extraction degrades gracefully to empty metadata and callers can probe
availability with :func:`ffmpeg_available` / :func:`ffprobe_available`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum, auto
from fractions import Fraction
from pathlib import Path
from typing import Final

from loguru import logger

from winnow.exceptions import MediaError
from winnow.media._audio_rules import load_probe_json
from winnow.media._coerce import (
    coerce_non_negative_float,
    coerce_non_negative_int,
)
from winnow.media._dates import parse_iso_datetime
from winnow.media._ffprobe import (
    FFMPEG,
    FFPROBE,
    BoundedRun,
    BoundedRunError,
    ffmpeg_available,
    ffprobe_available,
    ffprobe_version,
    find_binary,
    run_bounded,
    run_command,
)
from winnow.media._stream_probe import (
    FileIdentity,
    ProbeSource,
    is_attached_pic,
    path_identity,
    probe_source,
)
from winnow.models.media import MediaMetadata

_PROBE_TIMEOUT_SECONDS: Final[float] = 30.0
"""Keep the existing 30 s ceiling for slow storage."""
_STDOUT_LIMIT: Final = 8 * 1024 * 1024
"""Audio header budget, over six times a 128-track file with a 1 MiB tag."""
_STDERR_LIMIT: Final = 64 * 1024
"""How much of the messages is kept. Damaged frames can cause far more."""
_FRAME_TIMEOUT_SECONDS: Final[float] = 60.0
_FORMATS: Final = (
    "mov,matroska,avi,mpegts,mpeg,flv,asf,ogg,rm,dv,mpegvideo,m4v,yuv4mpegpipe,"
    "flic,bink,smk,nsv,mv,mp3,wav,aiff,jpegxs_pipe,png_pipe,"
    "h264,hevc,ivf,mxf,wtv,nut"
)


_MNG_SIGNATURE: Final = b"\x8aMNG\r\n\x1a\n"
_SHOW = ("-print_format", "json", "-show_format", "-show_streams")
_NO_REFERENCES = ("-enable_drefs", "0", "-use_absolute_path", "0")


class VideoStatus(StrEnum):
    """Outcome of one video metadata read."""

    OK = auto()
    BACKEND_UNAVAILABLE = "backend-unavailable"
    INPUT_UNREADABLE = "input-unreadable"
    TIMEOUT = auto()
    OUTPUT_LIMIT = "output-limit"
    EXIT_NONZERO = "exit-nonzero"
    UNRECOGNIZED_OUTPUT = "unrecognized-output"


@dataclass(frozen=True, slots=True)
class VideoProbe:
    """Raw ffprobe evidence. Lossy tag names retain their spelling across sections."""

    status: VideoStatus
    binary: str | None = None
    version: str | None = None
    before: FileIdentity | None = None
    after: FileIdentity | None = None
    stderr_lines: tuple[str, ...] = ()
    format: Mapping[str, object] = field(default_factory=dict)
    streams: tuple[Mapping[str, object], ...] = ()
    lossy_tags: frozenset[str] = frozenset()


def probe_video(path: Path) -> VideoProbe:
    """Read one bounded header, rejecting changes to the opened file or its name."""
    before = path_identity(path)
    if before is None:
        return VideoProbe(VideoStatus.INPUT_UNREADABLE)
    binary = find_binary(FFPROBE)
    if binary is None:
        return VideoProbe(VideoStatus.BACKEND_UNAVAILABLE, before=before)
    result = VideoProbe(
        VideoStatus.INPUT_UNREADABLE, binary, ffprobe_version(binary), before
    )
    try:
        with probe_source(path, binary, kind="video") as source:
            if source.identity() != before:
                return replace(result, after=path_identity(path))
            options = _input_options(path, source)
            argv = [binary, "-hide_banner", "-v", "error"]
            argv.extend(("-protocol_whitelist", source.protocol))
            argv.extend(("-format_whitelist", _FORMATS))
            run = run_bounded(
                [*argv, *_NO_REFERENCES, *_SHOW, *options, *source.input_args],
                stdin=source.stdin,
                timeout=_PROBE_TIMEOUT_SECONDS,
                stdout_limit=_STDOUT_LIMIT,
                stderr_limit=_STDERR_LIMIT,
                trim_stderr=True,
            )
            result = replace(
                result,
                after=path_identity(path),
                stderr_lines=tuple(run.stderr.decode(errors="replace").splitlines()),
            )
            unchanged = result.after == before == source.identity()
    except MediaError as exc:
        reason = str(exc.context.details.get("error", exc))
        return replace(result, stderr_lines=(reason,))
    except (OSError, BoundedRunError) as exc:
        return replace(
            result, status=VideoStatus.BACKEND_UNAVAILABLE, stderr_lines=(str(exc),)
        )
    return _decode(result, run) if unchanged else result


def _input_options(path: Path, source: ProbeSource) -> tuple[str, ...]:
    """Name the decoder for MNG, which is not recognised without its suffix.

    Never allow image2 instead: it treats names as patterns and can open
    neighbouring files.
    """
    if path.suffix.lower() != ".mng":
        return ()
    try:
        head = os.read(source.stdin, len(_MNG_SIGNATURE))
        source.rewind()
    except OSError as exc:
        raise MediaError(
            "cannot read video file",
            operation="extract_video_metadata",
            file_path=path,
            details={"error": str(exc)},
        ) from exc
    return ("-f", "png_pipe") if head == _MNG_SIGNATURE else ()


def _decode(result: VideoProbe, run: BoundedRun) -> VideoProbe:
    """Keep process failures separate from malformed JSON and lossy tags."""
    if run.timed_out:
        return replace(result, status=VideoStatus.TIMEOUT)
    if run.overflowed:
        return replace(result, status=VideoStatus.OUTPUT_LIMIT)
    if run.returncode:
        return replace(result, status=VideoStatus.EXIT_NONZERO)
    invalid = replace(result, status=VideoStatus.UNRECOGNIZED_OUTPUT)
    try:
        data = load_probe_json(run.stdout, repeated_keys=True)
    except RecursionError:
        data = None
    if data is None or not isinstance(container := data.get("format"), dict):
        return invalid
    streams = data.get("streams")
    if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
        return invalid
    lossy = frozenset(
        key
        for section in (container, *streams)
        if isinstance(tags := section.get("tags"), dict)
        for key, value in tags.items()
        if isinstance(value, str) and "\ufffd" in value
    )
    return replace(
        result,
        status=VideoStatus.OK,
        format=container,
        streams=tuple(streams),
        lossy_tags=lossy,
    )


def extract_video_metadata(path: Path) -> MediaMetadata:
    """Extract metadata from a video file using ffprobe.

    When ffprobe is unavailable the call degrades gracefully: an empty
    :class:`MediaMetadata` is returned and a warning is logged. Callers that need
    to distinguish "no FFmpeg" from "no metadata" can check
    :func:`ffprobe_available`.

    Args:
        path: Filesystem path to the video.

    Returns:
        Metadata populated with duration, resolution, codec, bitrate, and frame
        rate where ffprobe can determine them.

    Raises:
        MediaError: If the file is missing, or ffprobe is present but fails to
            probe the file.
    """
    result = probe_video(path)
    if result.status == VideoStatus.BACKEND_UNAVAILABLE and result.binary is None:
        logger.warning(
            "ffprobe not found; returning empty metadata for {}",
            path,
        )
        return MediaMetadata()
    if result.status != VideoStatus.OK:
        raise MediaError(
            f"ffprobe failed to read video ({result.status})",
            operation="extract_video_metadata",
            file_path=path,
            details={"stderr": "\n".join(result.stderr_lines)},
        )

    return _parse_ffprobe_output(result)


def read_video_tags(path: Path) -> dict[str, str]:
    """Read container-level tags from a video file using ffprobe.

    Returns the ``format.tags`` mapping reported by ``ffprobe -show_format``
    with lower-cased keys. The call never raises for a readable file: a missing
    ffprobe, a non-zero exit, unparseable output, or an absent ``tags`` block
    all degrade to an empty mapping.

    Args:
        path: Filesystem path to the video.

    Returns:
        Mapping of lower-cased tag key to its stringified value. Empty when
        ffprobe is missing, cannot be launched, times out, exits non-zero, or
        reports no tags.

    Raises:
        MediaError: If the path is not a file.
    """
    result = probe_video(path)
    if result.before is None:
        raise MediaError(
            "video file does not exist",
            operation="read_video_tags",
            file_path=path,
        )

    tags = result.format.get("tags")
    if not isinstance(tags, dict):
        return {}
    return {str(key).lower(): str(value) for key, value in tags.items()}


def extract_frame(
    path: Path,
    destination: Path,
    *,
    timestamp_seconds: float = 0.0,
) -> Path:
    """Extract a single frame from a video to an image file.

    Args:
        path: Source video path.
        destination: Path where the extracted frame image is written. The image
            format is inferred from its suffix.
        timestamp_seconds: Seek position in seconds for the captured frame.

    Returns:
        The destination path that was written.

    Raises:
        MediaError: If ffmpeg is unavailable, the source is missing, the
            timestamp is negative, or the extraction fails.
    """
    if not path.is_file():
        raise MediaError(
            "video file does not exist",
            operation="extract_frame",
            file_path=path,
        )

    if timestamp_seconds < 0:
        raise MediaError(
            "timestamp_seconds must be non-negative",
            operation="extract_frame",
            file_path=path,
            details={"timestamp_seconds": timestamp_seconds},
        )

    binary = find_binary(FFMPEG)
    if binary is None:
        raise MediaError(
            "ffmpeg not found; cannot extract frame",
            operation="extract_frame",
            file_path=path,
        )

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise MediaError(
            "failed to create destination directory for frame extraction",
            operation="extract_frame",
            file_path=destination,
            details={"error": str(exc)},
        ) from exc
    argv = [
        binary,
        "-y",
        "-ss",
        str(timestamp_seconds),
        "-i",
        str(path.absolute()),
        "-frames:v",
        "1",
        str(destination.absolute()),
    ]
    completed = run_command(
        argv=argv,
        timeout=_FRAME_TIMEOUT_SECONDS,
        operation="extract_frame",
        path=path,
    )
    if completed.returncode != 0 or not destination.is_file():
        raise MediaError(
            "ffmpeg failed to extract frame",
            operation="extract_frame",
            file_path=path,
            details={"stderr": completed.stderr.strip()},
        )
    return destination


def _parse_ffprobe_output(result: VideoProbe) -> MediaMetadata:
    """Read facts from the first non-cover video stream and the container."""
    video_stream = next(
        (
            s
            for s in result.streams
            if s.get("codec_type") == "video" and not is_attached_pic(s)
        ),
        {},
    )
    container = result.format

    duration = coerce_non_negative_float(
        _first_available(video_stream.get("duration"), container.get("duration")),
    )
    bitrate = coerce_non_negative_int(
        _first_available(video_stream.get("bit_rate"), container.get("bit_rate")),
        via_float=True,
    )
    codec = video_stream.get("codec_name")

    return MediaMetadata(
        width=coerce_non_negative_int(video_stream.get("width"), via_float=True),
        height=coerce_non_negative_int(video_stream.get("height"), via_float=True),
        duration_seconds=duration,
        codec=codec if isinstance(codec, str) else None,
        bitrate=bitrate,
        frame_rate=_parse_frame_rate(video_stream.get("avg_frame_rate")),
        captured_at=_parse_creation_time(container.get("tags")),
    )


def _parse_creation_time(tags: object) -> datetime | None:
    """Parse ``creation_time`` from an ffprobe ``format.tags`` mapping.

    Args:
        tags: The ``format.tags`` value from ffprobe JSON, if any.

    Returns:
        Parsed creation datetime, or ``None`` when the tags block is missing,
        malformed, or lacks a parseable ``creation_time``.
    """
    if not isinstance(tags, dict):
        return None
    value = tags.get("creation_time")
    if not isinstance(value, str) or "\ufffd" in value:
        return None
    return parse_iso_datetime(value)


def _first_available(*values: object) -> object:
    """Return the first ffprobe value that is present and usable.

    ffprobe reports missing stream-level fields as the literal string
    ``"N/A"``, which is truthy and would otherwise mask a real value in the
    container-level fallback.

    Args:
        values: Candidate values in priority order.

    Returns:
        The first value that is neither None nor ``"N/A"``, or None.
    """
    for value in values:
        if value is None or value == "N/A":
            continue
        return value
    return None


def _parse_frame_rate(value: object) -> float | None:
    """Convert an ffprobe frame-rate fraction to frames per second.

    Args:
        value: Frame-rate expression such as ``"30000/1001"`` or ``"0/0"``.

    Returns:
        Frames per second, or ``None`` when the value is missing or degenerate.
    """
    if not isinstance(value, str) or "/" not in value:
        return None
    try:
        fraction = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    if fraction <= 0:
        return None
    return float(fraction)


__all__ = [
    "VideoProbe",
    "VideoStatus",
    "probe_video",
    "extract_frame",
    "extract_video_metadata",
    "ffmpeg_available",
    "ffprobe_available",
    "read_video_tags",
]
