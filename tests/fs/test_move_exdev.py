"""Cross-device moves must prove the copy before giving up the source."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from io import FileIO
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    abort_after,
    describe_tree,
    file_versions,
    split_devices,
)
from winnow.exceptions import PipelineError
from winnow.fs import (
    FileSystemOperationError,
    FileSystemRecoveryError,
    _exclusive_rename,
    atomic_move,
    transaction,
)
from winnow.pipeline.commands import MoveFile

ORIGINAL = b"ONLY-ORIGINAL"
EDIT = b"EDIT-ORIGINAL"


@pytest.fixture
def pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Force EXDEV only for renames between folders."""
    split_devices(monkeypatch)
    source, target = tmp_path / "source", tmp_path / "disk" / "target"
    target.parent.mkdir()
    source.write_bytes(ORIGINAL)
    return source, target


@pytest.mark.parametrize(
    "damage", [b"CORRUPTED-COPY", EDIT, b"x"], ids=["bad", "equal", "short"]
)
@pytest.mark.parametrize("command", [False, True], ids=["helper", "command"])
def test_corrupt_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    damage: bytes,
    command: bool,
) -> None:
    """A successful copy call can leave a unique, untrusted entry in staging."""
    source, target = pair
    if command:
        target.write_bytes(b"old")

    def corrupt(*, destination: Path, **_: object) -> None:
        """Return success with different bytes."""
        destination.write_bytes(damage)

    monkeypatch.setattr(transaction, "copy_path", corrupt)
    with pytest.raises(
        PipelineError if command else FileSystemRecoveryError
    ) as failure:
        if command:
            MoveFile(source, target).execute()
        else:
            atomic_move(source, target, backup=False)
    assert_that(source.read_bytes()).is_equal_to(ORIGINAL)
    if command:
        assert_that(target.read_bytes()).is_equal_to(b"old")
    else:
        assert_that(target.exists()).is_false()
    assert_that(file_versions(tmp_path)).contains_only(
        ORIGINAL, damage, *([b"old"] if command else [])
    )
    for path in tmp_path.rglob("*.tmp"):
        assert_that(str(failure.value)).contains(str(path))


@pytest.mark.parametrize("directory", [False, True], ids=["file", "published-parent"])
def test_failed_flush(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    directory: bool,
) -> None:
    """The source stays put on either disk error, even after publication."""
    source, target = pair
    before = describe_tree(tmp_path)
    real = os.fsync

    def fail(fd: int) -> None:
        """Report a writeback error."""
        if stat.S_ISDIR(os.fstat(fd).st_mode) == directory:
            raise OSError(errno.EIO, "writeback")
        real(fd)

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(FileSystemOperationError, match="writeback") as failure:
        atomic_move(source, target, backup=False)
    if directory:
        before["disk/target"] = ORIGINAL
        assert_that(str(failure.value)).contains(str(source), str(target))
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def _save(path: Path) -> None:
    """Keep the original length and timestamp."""
    info = path.stat()
    path.write_bytes(EDIT)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))


@pytest.mark.parametrize("when", ["copy", "publish", "retire", "published", "occupied"])
def test_late_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    when: str,
) -> None:
    """Even a save that restores mtime just before retirement survives."""
    source, target = pair
    copy, exclusive = transaction.copy_path, _exclusive_rename.rename_exclusive

    def copying(*, source: Path, destination: Path, **_: object) -> None:
        """Change the source right after its bytes were copied."""
        copy(source=source, destination=destination)
        if when == "copy":
            _save(source)

    def rename(path: Path, dest: Path) -> None:
        """Inject changes around the exclusive operation."""
        if path == source and dest.parent == source.parent:
            if when in ("retire", "occupied"):
                _save(source)
            elif when == "published":
                _save(target)
        if path.parent == target.parent and dest == target and when == "publish":
            _save(source)
        exclusive(path, dest)
        if when == "occupied" and path == source:
            source.write_bytes(b"new")

    monkeypatch.setattr(transaction, "copy_path", copying)
    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", rename)
    with pytest.raises(FileSystemRecoveryError) as failure:
        atomic_move(source, target, backup=False)
    expected = [ORIGINAL, EDIT] + ([b"new"] if when == "occupied" else [])
    assert_that(sorted(file_versions(tmp_path))).is_equal_to(sorted(expected))
    assert_that(
        sorted(p.read_bytes() for p in failure.value.retained_paths)
    ).is_equal_to(sorted(expected))
    if when != "occupied":
        assert_that(source.read_bytes()).is_equal_to(
            ORIGINAL if when == "published" else EDIT
        )
    assert_that(target.exists()).is_equal_to(when != "copy")


@pytest.mark.parametrize("interrupt", [False, True], ids=["read-error", "interrupt"])
@pytest.mark.parametrize("late", [False, True], ids=["staged", "published"])
def test_failed_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    interrupt: bool,
    late: bool,
) -> None:
    """An interrupted hash must also unwind an already renamed source."""
    source, target = pair
    target.write_bytes(b"old")
    before = describe_tree(tmp_path)
    original = source.stat()
    digest = hashlib.file_digest

    def fail(stream: FileIO, name: str) -> object:
        """Fail once the staged file is being read."""
        staged = not os.path.samestat(original, os.fstat(stream.fileno()))
        if staged and source.exists() != late:
            if interrupt:
                raise KeyboardInterrupt
            raise OSError(errno.EIO, "read error")
        return digest(stream, name)

    monkeypatch.setattr(hashlib, "file_digest", fail)
    with pytest.raises(KeyboardInterrupt if interrupt else FileSystemOperationError):
        atomic_move(source, target, backup=False)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("kind", ["folder", "link", "child-link"])
def test_wrong_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    kind: str,
) -> None:
    """Check nested bytes and raw link text without following the link."""
    source, target = pair
    source.unlink()
    if kind != "link":
        source.mkdir()
    item = source if kind == "link" else source / "child"
    if kind == "folder":
        item.write_bytes(ORIGINAL)
    else:
        item.symlink_to("missing/")
    before = describe_tree(tmp_path)
    copy = transaction.copy_path

    def damage(*, source: Path, destination: Path, **_: object) -> None:
        """Alter one copied leaf."""
        copy(source=source, destination=destination)
        leaf = destination if kind == "link" else destination / "child"
        if kind == "folder":
            leaf.write_bytes(EDIT)
        else:
            leaf.unlink()
            leaf.symlink_to("missing")

    monkeypatch.setattr(transaction, "copy_path", damage)
    with pytest.raises(FileSystemRecoveryError) as failure:
        atomic_move(source, target, backup=False)
    (staged,) = (p for p in failure.value.retained_paths if p != source)
    name = str(staged.relative_to(tmp_path))
    if kind != "link":
        before[name] = "directory"
        name += "/child"
    before[name] = EDIT if kind == "folder" else "-> missing"
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("backup", [False, True], ids=["free", "replace"])
def test_verified_reversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    backup: bool,
) -> None:
    """A volume that cannot flush directories still supports rollback and undo."""
    source, target = pair
    if backup:
        target.write_bytes(b"old")
    before = describe_tree(tmp_path)
    sync = os.fsync

    def unsupported(fd: int) -> None:
        """Reject directory fsync alone."""
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "unsupported")
        sync(fd)

    monkeypatch.setattr(os, "fsync", unsupported)
    abort_after(lambda txn: txn.move(source, target), backup=backup)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    command = MoveFile(source, target, backup=backup)
    command.execute()
    command.undo()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_late_occupant_on_flush_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
) -> None:
    """A failed publication flush must name the backup and both live versions."""
    source, target = pair
    target.write_bytes(b"old")
    sync = os.fsync

    def replace_before_error(fd: int) -> None:
        """Save a replacement just as the publication directory flush fails."""
        if stat.S_ISDIR(os.fstat(fd).st_mode) and target.read_bytes() == ORIGINAL:
            target.unlink()
            target.write_bytes(EDIT)
            raise OSError(errno.EIO, "writeback")
        sync(fd)

    monkeypatch.setattr(os, "fsync", replace_before_error)
    with pytest.raises(PipelineError, match="writeback") as failure:
        MoveFile(source, target).execute()
    assert_that(source.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(target.read_bytes()).is_equal_to(EDIT)
    assert_that(sorted(file_versions(tmp_path))).is_equal_to(
        sorted([ORIGINAL, EDIT, b"old", b"old"])
    )
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert_that(str(failure.value)).contains(str(path))


@pytest.mark.parametrize("kind", ["file", "folder", "pipe"])
def test_unverifiable_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pair: tuple[Path, Path],
    kind: str,
) -> None:
    """A nested flush error or unsupported child stops the whole move."""
    source, target = pair
    source.unlink()
    child = source / "sub" / "entry"
    child.parent.mkdir(parents=True)
    if kind == "pipe":
        os.mkfifo(child)
    else:
        child.write_bytes(ORIGINAL)
    sync = os.fsync

    def fail(fd: int) -> None:
        """Fail the first nested file or directory flush."""
        if stat.S_ISDIR(os.fstat(fd).st_mode) == (kind == "folder"):
            raise OSError(errno.EIO, "writeback")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail)
    message = "unsupported" if kind == "pipe" else "writeback"
    with pytest.raises(FileSystemOperationError, match=message):
        atomic_move(source, target, backup=False)
    assert_that(set(tmp_path.rglob("*"))).is_equal_to(
        {source, child.parent, child, target.parent}
    )
    if kind == "pipe":
        assert_that(child.is_fifo()).is_true()
    else:
        assert_that(child.read_bytes()).is_equal_to(ORIGINAL)


@pytest.mark.parametrize("folder", [False, True], ids=["file", "folder"])
def test_source_volume_without_exclusive_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: bool
) -> None:
    """Photos come off a memory card, which on macOS has no exclusive rename."""
    source, target = tmp_path / "card" / "a", tmp_path / "disk" / "b"
    for parent in (source.parent, target.parent):
        parent.mkdir()
    if folder:
        source.mkdir()
    (source / "child" if folder else source).write_bytes(b"photo")
    split_devices(monkeypatch)
    rename = _exclusive_rename.rename_exclusive

    def refuse_on_card(old: Path, new: Path) -> None:
        if old.parent == source.parent and new.parent == source.parent:
            raise _exclusive_rename.ExclusiveRenameUnsupportedError(
                errno.ENOTSUP, "exclusive rename is not supported on this filesystem"
            )
        rename(old, new)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", refuse_on_card)
    atomic_move(source, target)
    assert_that(list(source.parent.iterdir())).is_empty()
    assert_that((target / "child" if folder else target).read_bytes()).is_equal_to(
        b"photo"
    )
