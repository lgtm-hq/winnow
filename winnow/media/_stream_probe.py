"""Shared guarded ffprobe inputs and stream types for detection (#393).

Matroska and WebM carry no media type in their header, and an MPEG
transport stream's program tables may be missing from its first bytes. For
those, detection asks ffprobe which streams the file holds. The call goes
through the shared runner in :mod:`winnow.media._ffprobe`
(:func:`~winnow.media._ffprobe.run_bounded`): a fixed argument vector, one
demuxer on the allow-list, only the ``fd`` protocol, bounded time and
output, never retried. ffprobe reads the descriptor detection already holds
open (``-fd 0 fd:``), never the file's name.

Without ffprobe, or with an ffprobe that lacks the ``fd`` protocol, the
check is unavailable and the caller reports unknown with a signal saying
so.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from winnow.exceptions import MediaError
from winnow.media._ffprobe import (
    FFPROBE,
    BoundedRunError,
    fd_protocol_supported,
    find_binary,
    run_bounded,
)
from winnow.models.media import MediaType

PROBE_TIMEOUT_SECONDS: Final[float] = 2.0
"""Longest a stream-type probe may run."""

PROBE_STDOUT_LIMIT: Final[int] = 1024 * 1024
"""Most stdout bytes a stream-type probe may write."""

PROBE_STDERR_LIMIT: Final[int] = 64 * 1024
"""Most stderr bytes a stream-type probe may write."""

_SHOW_ENTRIES: Final[str] = "stream=index,codec_type:stream_disposition=attached_pic"

_CODEC_TYPES: Final[dict[str, MediaType]] = {
    "video": MediaType.VIDEO,
    "audio": MediaType.AUDIO,
}


_DESCRIPTOR_DIR: Final[Path] = Path("/dev/fd")
FileIdentity = tuple[int, int, int, int]
"""Device, inode, size and modification time in nanoseconds."""


def file_identity(info: os.stat_result) -> FileIdentity:
    """Identify a file and its revision from stat or fstat."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def path_identity(path: Path) -> FileIdentity | None:
    """Identify the file a name currently points to, if accessible."""
    try:
        info = path.stat()
        return file_identity(info) if stat.S_ISREG(info.st_mode) else None
    except OSError:
        return None


@dataclass(frozen=True, slots=True)
class ProbeSource:
    """One regular file, passed on stdin or through a private, suffixless link."""

    stdin: int
    size: int
    protocol: str
    input_args: tuple[str, ...]
    named_path: Path | None = None

    def rewind(self) -> None:
        """Reset the shared offset between the audio header and packet reads."""
        os.lseek(self.stdin, 0, os.SEEK_SET)

    def identity(self) -> FileIdentity:
        """Identify the open file."""
        return file_identity(os.fstat(self.stdin))

    def path_matches(self) -> bool:
        """Check the target when the link cannot point at stdin (A12g)."""
        return (
            self.named_path is None or path_identity(self.named_path) == self.identity()
        )


@contextlib.contextmanager
def probe_source(path: Path, binary: str, *, kind: str) -> Iterator[ProbeSource]:
    """Open once, nonblocking so even a FIFO swapped in cannot stall the caller.

    Prefer fd: then a link to the child's stdin. Only without /dev/fd does
    the link use the original path, checked against the descriptor (A6, A12g).
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with contextlib.ExitStack() as stack:
        try:
            action = f"cannot open {kind} file"
            fd = os.open(path, flags)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise MediaError(
                    f"{kind} path is not a regular file",
                    operation=f"extract_{kind}_metadata",
                    file_path=path,
                )
            if fd_protocol_supported(binary):
                source = ProbeSource(fd, info.st_size, "fd", ("-fd", "0", "fd:"))
            else:
                action = f"cannot link {kind} file for ffprobe"
                folder = stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="winnow-ffprobe-")
                )
                link = Path(folder) / "input"
                target = None if _DESCRIPTOR_DIR.is_dir() else path.absolute()
                link.symlink_to(target or _DESCRIPTOR_DIR / "0")
                source = ProbeSource(
                    fd, info.st_size, "file", (f"file:{link}",), target
                )
        except OSError as exc:
            raise MediaError(
                action,
                operation=f"extract_{kind}_metadata",
                file_path=path,
                details={"error": str(exc)},
            ) from exc
        yield source


def is_attached_pic(stream: Mapping[str, object]) -> bool:
    """Report whether ffprobe marked a stream as cover art."""
    return disposition_set(stream, "attached_pic")


def disposition_set(stream: Mapping[str, object], key: str) -> bool:
    """Accept only the integer one for a set disposition bit."""
    disposition = stream.get("disposition")
    value = disposition.get(key) if isinstance(disposition, dict) else None
    return isinstance(value, int) and not isinstance(value, bool) and value == 1


@dataclass(frozen=True, slots=True)
class StreamProbe:
    """What ffprobe established about a file's streams.

    Args:
        media_type: Video when a video stream that is not cover art exists,
            audio when no such stream exists and an audio stream does,
            otherwise ``None``.
        detail: The evidence, or why the check was unavailable or failed.
        available: Whether ffprobe could inspect the file at all.
    """

    media_type: MediaType | None
    detail: str
    available: bool


def probe_stream_types(descriptor: int, *, demuxer: str) -> StreamProbe:
    """Ask ffprobe for the stream types of an open file.

    Args:
        descriptor: Open descriptor of the regular file; it is rewound
            first and its offset is left wherever ffprobe stopped.
        demuxer: The only demuxer ffprobe may use, such as ``"matroska"``.

    Returns:
        The stream evidence, or an unavailable or failed check.
    """
    binary = find_binary(FFPROBE)
    if binary is None:
        return StreamProbe(None, "unavailable=ffprobe not found on PATH", False)
    if not fd_protocol_supported(binary):
        return StreamProbe(None, "unavailable=ffprobe lacks the fd protocol", False)
    argv = [
        binary,
        "-hide_banner",
        "-v",
        "error",
        "-protocol_whitelist",
        "fd",
        "-format_whitelist",
        demuxer,
        "-show_entries",
        _SHOW_ENTRIES,
        "-of",
        "json",
        "-fd",
        "0",
        "fd:",
    ]
    try:
        os.lseek(descriptor, 0, os.SEEK_SET)
        run = run_bounded(
            argv,
            stdin=descriptor,
            timeout=PROBE_TIMEOUT_SECONDS,
            stdout_limit=PROBE_STDOUT_LIMIT,
            stderr_limit=PROBE_STDERR_LIMIT,
        )
    except (OSError, BoundedRunError) as exc:
        return StreamProbe(None, f"unavailable=ffprobe could not run: {exc}", False)
    if run.breached:
        return StreamProbe(None, "ffprobe=exceeded its time or output bound", True)
    if run.returncode != 0:
        return StreamProbe(None, f"ffprobe=exit {run.returncode}", True)
    return _interpret(run.stdout)


def _interpret(stdout: bytes) -> StreamProbe:
    """Classify ffprobe's JSON stream list.

    Args:
        stdout: ffprobe's JSON output.

    Returns:
        The stream evidence.
    """
    try:
        data = json.loads(stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return StreamProbe(None, "ffprobe=unreadable output", True)
    streams = data.get("streams") if isinstance(data, dict) else None
    if not isinstance(streams, list):
        return StreamProbe(None, "ffprobe=no stream list", True)
    kinds: list[str] = []
    for stream in streams:
        if not isinstance(stream, dict):
            return StreamProbe(None, "ffprobe=malformed stream entry", True)
        kind = stream.get("codec_type")
        cover = is_attached_pic(stream)
        kinds.append("cover" if cover and kind == "video" else str(kind))
    listed = ",".join(kinds) or "(none)"
    for kind, media_type in _CODEC_TYPES.items():
        if kind in kinds:
            return StreamProbe(media_type, f"ffprobe streams={listed}", True)
    return StreamProbe(None, f"ffprobe streams={listed}", True)


__all__ = [
    "PROBE_STDERR_LIMIT",
    "PROBE_STDOUT_LIMIT",
    "PROBE_TIMEOUT_SECONDS",
    "StreamProbe",
    "probe_stream_types",
]
