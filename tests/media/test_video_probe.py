"""Video probe contracts with fake and real ffprobe binaries."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from struct import pack
from typing import Any

import pytest
from assertpy import assert_that

from tests.media.bmff_support import box
from tests.media.detect_support import (
    AUDIO_FIXTURES,
    FIXTURES,
    needs_ffprobe,
    run_ffmpeg,
)
from tests.media.library_support import _mng
from tests.media.test_ffprobe_runner import _wait_gone
from winnow.exceptions import MediaError
from winnow.media import _stream_probe, probe_video, video
from winnow.media._ffprobe import BoundedRun, run_bounded, run_command


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a fake ffprobe with working capability checks."""
    binary = tmp_path / "ffprobe"
    binary.write_text(
        '#!/bin/sh\ncase "$*" in\n'
        '-version) echo "ffprobe version 9.0.2"; exit;;\n'
        '*-protocols) echo "Input:"; echo fd; exit;;\nesac\n'
        'exec /bin/sh "$0.run"\n',
    )
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    return tmp_path / "ffprobe.run"


def test_read_video_tags_non_utf8_output_does_not_raise(
    fake: Path,
    fixtures_dir: Path,
) -> None:
    """A bad byte is an output failure for both wrappers."""
    fake.write_text(r"""printf '{"format":{"tags":{"title":"Gr\374n"}}}'""")
    path = fixtures_dir / "sample.mp4"
    assert_that(video.read_video_tags(path)).is_equal_to({})
    with pytest.raises(MediaError):
        video.extract_video_metadata(path)
    assert_that(probe_video(path).status).is_equal_to("unrecognized-output")


@pytest.mark.parametrize("order", ["cv", "vc", "c", "a", "vx"])
def test_video_metadata_skips_attached_picture(fake: Path, order: str) -> None:
    """Only the first moving video stream supplies video facts."""
    tracks = {
        "c": '{"codec_type":"video","codec_name":"mjpeg","width":500,"height":500,'
        '"disposition":{"attached_pic":1}}',
        "v": '{"codec_type":"video","codec_name":"h264","width":1920,"height":1080,'
        '"avg_frame_rate":"30/1"}',
        "a": '{"codec_type":"audio"}',
        "x": '{"codec_type":"video","width":640}',
    }
    streams = ",".join(tracks[key] for key in order)
    fake.write_text(f"""echo '{{"format":{{}},"streams":[{streams}]}}'""")
    result = video.extract_video_metadata(fake)
    expected = (1920, 1080, "h264", 30.0) if "v" in order else (None,) * 4
    assert_that(
        (result.width, result.height, result.codec, result.frame_rate)
    ).is_equal_to(expected)


def test_probe_video_backend_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing program is distinct from an unreadable input."""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert_that(probe_video(FIXTURES / "sample.mp4").status).is_equal_to(
        "backend-unavailable"
    )
    assert_that(probe_video(tmp_path / "absent").status).is_equal_to("input-unreadable")


def test_probe_video_timeout_kills_group(
    fake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child announces its pid through stderr before blocking."""
    monkeypatch.setattr(video, "_PROBE_TIMEOUT_SECONDS", 1)
    fake.write_text('/bin/sleep 60 & echo "$!" >&2; wait')
    result = probe_video(fake)
    assert_that(result.status).is_equal_to("timeout")
    assert_that(_wait_gone(int(result.stderr_lines[0]))).is_true()


def test_probe_video_output_limit(fake: Path) -> None:
    """The answer may not overflow or trigger a retry."""
    fake.write_text('echo run >> "$0.calls"; /bin/cat /dev/zero')
    assert_that(probe_video(fake).status).is_equal_to("output-limit")
    assert_that(Path(f"{fake}.calls").read_text()).is_equal_to("run\n")


def test_many_messages_do_not_discard_the_answer(fake: Path) -> None:
    """A damaged video can cause a message per frame beside good details."""
    fake.write_text(
        "echo first >&2; /usr/bin/head -c 3000000 /dev/zero >&2; "
        """echo '{"format":{"duration":"12"},"streams":[]}'"""
    )
    result = probe_video(fake)
    assert_that(result.status).is_equal_to("ok")
    assert_that(result.format["duration"]).is_equal_to("12")
    assert_that(result.stderr_lines[0]).is_equal_to("first")
    assert_that(len("".join(result.stderr_lines))).is_less_than(65 * 1024)


def test_endless_messages_end_with_the_time_limit(
    fake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dropping messages does not remove the limit on time."""
    monkeypatch.setattr(video, "_PROBE_TIMEOUT_SECONDS", 1)
    fake.write_text("exec /bin/cat /dev/zero >&2")
    assert_that(probe_video(fake).status).is_equal_to("timeout")


def test_tag_names_that_become_equal(fake: Path) -> None:
    """Two names with different invalid bytes both turn into the same text."""
    fake.write_text(
        """echo '{"format":{"tags":{"NA\ufffdV":"a","NA\ufffdV":"b"}},"streams":[]}'"""
    )
    result = probe_video(fake)
    assert_that(result.status).is_equal_to("ok")
    assert_that(result.format["tags"]).is_equal_to({"NA\ufffdV": "b"})


def test_probe_video_exit_nonzero_keeps_stderr(fake: Path) -> None:
    """The backend and its diagnostic lines survive failure."""
    fake.write_text("echo first >&2; echo second >&2; exit 1")
    result = probe_video(fake)
    assert_that(result.status).is_equal_to("exit-nonzero")
    assert_that(result.stderr_lines).is_equal_to(("first", "second"))
    assert_that(result.version).is_equal_to("ffprobe version 9.0.2")


@pytest.mark.parametrize("fd", [True, False])
@pytest.mark.parametrize(
    "change", ['echo x >> "$0"', '/bin/rm "$0"', '/bin/mv "$0.new" "$0"']
)
def test_probe_video_input_changed(
    fake: Path, monkeypatch: pytest.MonkeyPatch, change: str, fd: bool
) -> None:
    """A changed descriptor or a swapped or removed name invalidates the response."""
    monkeypatch.setattr(_stream_probe, "fd_protocol_supported", lambda _: fd)
    fake.with_suffix(".run.new").touch()
    fake.write_text(
        """echo '{"format":{},"streams":[]}'; echo ran > "$0.calls"\n""" + change
    )
    result = probe_video(fake)
    assert_that(Path(f"{fake}.calls").read_text()).is_equal_to("ran\n")
    assert_that(result.status).is_equal_to("input-unreadable")
    assert_that(result.after).is_not_equal_to(result.before)


def test_probe_video_says_why_the_input_was_not_read(
    fake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full or missing temporary folder is not a damaged video."""

    def refuse(**_: object) -> None:
        raise OSError("no room for the link")

    monkeypatch.setattr(_stream_probe, "fd_protocol_supported", lambda _: False)
    monkeypatch.setattr(tempfile, "TemporaryDirectory", refuse)
    fake.touch()
    result = probe_video(fake)
    assert_that(result.status).is_equal_to("input-unreadable")
    assert_that(result.stderr_lines).is_equal_to(("no room for the link",))


def test_mng_header_without_pread(
    fake: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows has no pread, and the program still starts at the first byte."""
    monkeypatch.delattr(os, "pread")
    path = tmp_path / "movie.mng"
    path.write_bytes(_mng())
    fake.write_text(
        """/usr/bin/head -c 4 | /usr/bin/tail -c 3 >&2; """
        """echo '{"format":{},"streams":[]}'"""
    )
    result = probe_video(path)
    assert_that(result.status).is_equal_to("ok")
    assert_that(result.stderr_lines).is_equal_to(("MNG",))


@needs_ffprobe
@pytest.mark.parametrize("ext", ["avi", "wav", "aiff"])
def test_probe_video_marks_replacement_characters_lossy(ext: str) -> None:
    """Preserve the damaged value and identify it for evidence consumers."""
    result = probe_video(AUDIO_FIXTURES / f"latin1_tag.{ext}")
    assert_that(result.format["tags"]).contains_entry({"title": "Gr\ufffdn"})
    assert_that(result.lossy_tags).contains("title")


_HEADERS = {
    "mng": _mng(),
    "jxsv": b"\xff\x10\xff\x50" + bytes(50),
    "mv": pack(">4sH10xdH2x4I548x", b"MOVI", 2, 25, 2, 0, 2, 16, 16),
    "flic": pack("<I4H116xIH10x", 144, 0xAF12, 1, 16, 16, 16, 0xF1FA),
    "smk": b"SMK2" + pack("<4I32xII44xIxB11x", 16, 16, 1, 40, 8, 4, 4, 1),
    "nsv": b"NSVsVP61NONE" + pack("<HHB2xB8x", 16, 16, 25, 64),
    "bink": b"BIKi" + pack("<11I8x", 48, 1, 8, 1, 16, 16, 25, 1, 0, 0, 48),
}


_MUXERS = {
    **dict.fromkeys("mov mp4 3gp 3g2 matroska avi m4v".split(), "mpeg4"),
    **dict.fromkeys("mpegts m2ts mpeg mpeg2video".split(), "mpeg2video"),
    "webm": "libvpx",
    "ogg": "libvpx",
    "flv": "flv",
    "rm": "rv10",
    "dv": "dvvideo",
    "asf": "wmv2",
    "yuv4mpegpipe": "rawvideo",
    # Not in the type tables, but read so far when the extension is wrong.
    "h264": "libx264",
    "hevc": "libx265",
    "ivf": "libvpx",
    "mxf": "mpeg2video",
    "wtv": "mpeg2video",
    "nut": "mpeg4",
}


def _reads_jpegxs() -> bool:
    """Older FFmpeg versions, 8.0 included, cannot read bare JPEG XS."""
    listing = run_command(
        argv=[str(shutil.which("ffprobe")), "-v", "error", "-demuxers"],
        timeout=30,
        operation="test",
        path=Path(),
    )
    return "jpegxs_pipe" in listing.stdout


@needs_ffprobe
@pytest.mark.parametrize("kind", [*_HEADERS, *_MUXERS])
def test_video_containers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Both the native input and private path must preserve video streams."""
    path = tmp_path / f"movie.{kind}"
    if kind == "jxsv" and not _reads_jpegxs():
        pytest.skip("this FFmpeg has no JPEG XS reader")
    if kind in _HEADERS:
        path.write_bytes(_HEADERS[kind])
    else:
        mux = "mpegts" if kind == "m2ts" else kind
        source = ("-f", "lavfi", "-i", "color=size=720x576:duration=0.2")
        # Cameras write 192-byte packets into .m2ts files.
        packets = ("-mpegts_m2ts_mode", "1") if kind == "m2ts" else ()
        codec = ("-c:v", _MUXERS[kind])
        run_ffmpeg(*source, *codec, *packets, "-f", mux, str(path))
    for native in (True, False):
        if not native:
            monkeypatch.setattr(_stream_probe, "fd_protocol_supported", lambda _: False)
        result = probe_video(path)
        assert_that(result.status).described_as(str(result.stderr_lines)).is_equal_to(
            "ok"
        )
        assert_that(result.streams[0]["codec_type"]).is_equal_to("video")


@needs_ffprobe
@pytest.mark.parametrize("fd", [True, False])
def test_other_formats_and_protocols_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fd: bool
) -> None:
    """FFmpeg reads subtitles by itself, so only the list keeps them out."""
    if not fd:
        monkeypatch.setattr(_stream_probe, "fd_protocol_supported", lambda _: False)
    commands: list[list[str]] = []

    def spy(argv: list[str], **options: Any) -> BoundedRun:
        commands.append(argv)
        return run_bounded(argv, **options)

    monkeypatch.setattr(video, "run_bounded", spy)
    path = tmp_path / "movie.mp4"
    path.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n\n")
    assert_that(probe_video(path).status).is_equal_to("exit-nonzero")
    allowed = commands[0][commands[0].index("-protocol_whitelist") + 1]
    assert_that(allowed).is_equal_to("fd" if fd else "file")


def _reference_movie(target: Path) -> bytes:
    """Replace the self-contained data reference with a QuickTime alias."""
    name = os.fsencode(target)
    kind = b"al\x69s"  # QuickTime's name for it, not a misspelt word
    alias = box(
        kind, bytes(154) + pack(">HH", 2, len(name)) + name + bytes(len(name) % 2)
    )
    data = bytearray((FIXTURES / "sample.mp4").read_bytes())
    original = box(b"url ", b"\0\0\0\1")
    for parent in (b"moov", b"trak", b"mdia", b"minf", b"dinf", b"dref"):
        pos = data.index(parent) - 4
        size = int.from_bytes(data[pos : pos + 4], "big")
        data[pos : pos + 4] = pack(">I", size + len(alias) - len(original))
    return bytes(data).replace(original, alias, 1)


@needs_ffprobe
@pytest.mark.parametrize("access", ["fd", "link", "name"])
def test_probe_video_never_opens_a_referenced_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, access: str
) -> None:
    """Opening the FIFO would block until the timeout, even on an invalid stream."""
    if access != "fd":
        monkeypatch.setattr(_stream_probe, "fd_protocol_supported", lambda _: False)
    if access == "name":  # As on a system without /dev/fd.
        monkeypatch.setattr(_stream_probe, "_DESCRIPTOR_DIR", tmp_path / "absent")
    monkeypatch.setattr(video, "_PROBE_TIMEOUT_SECONDS", 2)
    target = tmp_path / "segment.ts"
    os.mkfifo(target)
    path = tmp_path / "movie.mov"
    for script in (
        f"ffconcat version 1.0\nfile '{target}'\n",
        f"#EXTM3U\n#EXT-X-TARGETDURATION:5\n#EXTINF:5,\n{target}\n#EXT-X-ENDLIST\n",
        f"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=500\n{target}\n",
    ):
        path.write_text(script)
        assert_that(probe_video(path).status).is_equal_to("exit-nonzero")
    path.write_bytes(_reference_movie(target))
    assert_that(probe_video(path).status).is_equal_to("ok")
    # A name that is also a pattern for numbered pictures.
    os.mkfifo(tmp_path / "frame001.mng")
    path = tmp_path / "frame%03d.mng"
    path.write_bytes(_mng())
    assert_that(probe_video(path).status).is_equal_to("ok")
