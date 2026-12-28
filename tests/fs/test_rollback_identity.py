"""Undo goes by what an entry is on the volume, not by how its path looks."""

from __future__ import annotations

import errno
import os
import shutil
import struct
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    abort_after,
    describe_tree,
    file_versions,
    named_paths,
    other_spelling,
    set_aside_files,
    split_devices,
)
from winnow.fs import FileSystemOperationError, FileSystemTransaction
from winnow.fs import _path_ops as path_ops_module
from winnow.fs._compare import is_companion, record_entry
from winnow.fs._ledger import RecoveryLedger

A = b"VERSION-A"
B = b"VERSION-B"
C = b"VERSION-C"

devices = pytest.mark.parametrize("cross_device", [False, True], ids=["one", "two"])


@pytest.fixture
def album(tmp_path: Path) -> Path:
    """Return a folder that holds a file and a folder with a file."""
    folder = tmp_path / "album"
    (folder / "sub").mkdir(parents=True)
    (folder / "x").write_bytes(A)
    (folder / "sub" / "y").write_bytes(B)
    return folder


def test_file_beside_a_backup_is_kept_if_only_its_case_differs(
    tmp_path: Path,
    album: Path,
) -> None:
    """Two names that the volume tells apart never count as one backup.

    Where the volume does not tell them apart, this overwrites the backup itself.
    """

    def steps(txn: FileSystemTransaction) -> None:
        """Copy the folder, back up a child, and write beside the backup."""
        txn.copy(album, tmp_path / "target")
        (backup,) = txn.delete(tmp_path / "target" / "x").backups
        backup.with_name(backup.name.swapcase()).write_bytes(C)

    transaction = abort_after(steps, backup=True)

    assert_that(file_versions(tmp_path)).contains(A, B, C)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(tmp_path / "target")


def test_file_is_kept_beside_a_name_restored_in_another_accent_form(
    tmp_path: Path,
    album: Path,
) -> None:
    """A capital variant does not hide behind an entry listed another way."""
    name = unicodedata.normalize("NFC", "xé")
    (album / name).write_bytes(A)
    target = tmp_path / "target"

    def steps(txn: FileSystemTransaction) -> None:
        """Copy the folder, delete by the other form, and add a capital one."""
        txn.copy(album, target)
        decomposed = target / unicodedata.normalize("NFD", name)
        txn.delete(decomposed if decomposed.exists() else target / name)
        (target / name.upper()).write_bytes(C)

    transaction = abort_after(steps)

    assert_that(file_versions(tmp_path)).contains(A, B, C)
    assert_that(transaction.rollback_errors).is_not_empty()
    assert_that(named_paths(transaction)).contains(target)


@pytest.mark.parametrize("operation", ["delete", "copy", "move", "mkdir"])
@pytest.mark.parametrize("role", ["source", "destination"])
@pytest.mark.parametrize("backup", [False, True], ids=["unbacked", "backed"])
def test_path_that_the_volume_refuses_stays_refused(
    tmp_path: Path,
    album: Path,
    operation: str,
    role: str,
    backup: bool,
) -> None:
    """Going up from a missing folder does not lead to a real file."""
    other = tmp_path / "other"
    other.write_bytes(C)
    before = describe_tree(tmp_path)
    refused = album / "missing" / ".." / "x"

    with pytest.raises(FileSystemOperationError):
        with FileSystemTransaction(backup=backup) as txn:
            if operation in ("delete", "mkdir"):
                getattr(txn, operation)(refused)
            elif role == "source":
                getattr(txn, operation)(refused, tmp_path / "new")
            else:
                getattr(txn, operation)(other, refused)

    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(list(tmp_path.rglob(".winnow-backups"))).is_empty()


@pytest.mark.parametrize("operation", ["delete", "move", "move-onto", "copy-onto"])
@pytest.mark.parametrize("backup", [False, True], ids=["unbacked", "backed"])
def test_working_folder_is_not_set_aside(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    backup: bool,
) -> None:
    """A path without a name of its own cannot be deleted or replaced."""
    (tmp_path / "other").write_bytes(C)
    before = describe_tree(tmp_path)
    monkeypatch.chdir(album)

    with pytest.raises(FileSystemOperationError):
        with FileSystemTransaction(backup=backup) as txn:
            if operation == "delete":
                txn.delete(Path("."))
            elif operation == "move":
                txn.move(Path("."), tmp_path / "new")
            elif operation == "move-onto":
                txn.move(tmp_path / "other", Path("."))
            else:
                txn.copy(tmp_path / "other", Path("."))

    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(list(tmp_path.rglob(".winnow-backups"))).is_empty()


def test_working_folder_can_be_copied(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading the working folder needs no name, and the copy is undone."""
    before = describe_tree(tmp_path)
    monkeypatch.chdir(album)

    transaction = abort_after(lambda txn: txn.copy(Path("."), tmp_path / "new"))

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("content", [A, b""], ids=["filled", "empty"])
@devices
def test_copy_of_a_backup_is_not_taken_for_the_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content: bytes,
    cross_device: bool,
) -> None:
    """A folder that holds copied backups may come back onto the first one."""
    first, second, third = (tmp_path / name for name in ("a", "b", "far/d"))
    first.mkdir()
    third.parent.mkdir()
    (first / "x").write_bytes(content)
    (first / "y").write_bytes(B)
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy, back up a child, copy the result, and move that back."""
        txn.copy(first, second)
        txn.delete(second / "x")
        txn.copy(second, third)
        txn.move(third, second)

    transaction = abort_after(steps, backup=True)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(set_aside_files(tmp_path)).is_empty()


@pytest.mark.parametrize("operation", ["copy", "delete", "move"])
def test_nothing_is_restored_into_a_folder_that_replaced_the_original(
    tmp_path: Path,
    operation: str,
) -> None:
    """Another real folder by the same name is not the folder of the step."""
    folder, other = tmp_path / "in", tmp_path / "other"
    folder.mkdir()
    (folder / "x").write_bytes(A)
    (tmp_path / "new").write_bytes(B)
    replacement: list[dict[str, bytes | str]] = []

    def steps(txn: FileSystemTransaction) -> None:
        """Apply the operation and replace the folder with all that is in it."""
        if operation == "copy":
            txn.copy(tmp_path / "new", folder / "x")
        elif operation == "delete":
            txn.delete(folder / "x")
        else:
            txn.move(folder / "x", tmp_path / "out")
        shutil.copytree(folder, other)
        shutil.rmtree(folder)
        other.rename(folder)
        replacement.append(describe_tree(folder))

    transaction = abort_after(steps)

    assert_that(describe_tree(folder)).is_equal_to(replacement[0])
    assert_that(transaction.rollback_errors).is_length(1)
    named = [path.read_bytes() for path in named_paths(transaction) if path.is_file()]
    assert_that(named).contains(A)


def test_nested_folders_that_are_gone_are_made_again(tmp_path: Path) -> None:
    """Files return to several levels that another program removed."""
    out = tmp_path / "out"
    out.mkdir()
    paths = [tmp_path / name for name in ("in/x", "in/sub/y", "in/sub/z")]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(A)
    before = describe_tree(tmp_path)

    def steps(txn: FileSystemTransaction) -> None:
        """Move every file out and remove the empty folders."""
        for path in paths:
            txn.move(path, out / path.name)
        shutil.rmtree(tmp_path / "in")

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_file_that_takes_the_private_name_after_the_link_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the entry that was published loses its private name."""
    path = tmp_path / "x"
    path.write_bytes(A)
    working_link = os.link
    taken: list[Path] = []

    def link_then_replace(src: Path, dst: Path, *, follow_symlinks: bool) -> None:
        """Publish the entry, then let another program take the staged name."""
        working_link(src, dst, follow_symlinks=follow_symlinks)
        other = tmp_path / "other"
        other.write_bytes(C)
        os.rename(other, src)
        taken.append(src)

    def steps(txn: FileSystemTransaction) -> None:
        """Delete the file and prepare the swap."""
        txn.delete(path)
        monkeypatch.setattr(os, "link", link_then_replace)

    transaction = abort_after(steps)

    assert_that(path.read_bytes()).is_equal_to(A)
    assert_that(taken[0].read_bytes()).is_equal_to(C)
    assert_that(named_paths(transaction)).contains(taken[0])


@pytest.mark.parametrize("operation", ["copy", "move"])
@pytest.mark.parametrize("place", ["link", "sub/link", "sub/y"])
@pytest.mark.parametrize("respelled", [False, True], ids=["same", "respelled"])
def test_folder_is_not_staged_inside_itself(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    place: str,
    respelled: bool,
) -> None:
    """The guard looks at where staging happens, not at where a link leads."""
    outside = tmp_path / "outside"
    outside.mkdir()
    for link in (album / "link", album / "sub" / "link"):
        link.symlink_to(outside)
    before = describe_tree(tmp_path)
    split_devices(monkeypatch)
    copied: list[Path] = []

    def note_copy(*, source: Path, destination: Path, **options: Any) -> None:
        """Copy as usual and note what was copied."""
        copied.append(source)
        path_ops_module.copy_path(source=source, destination=destination, **options)

    monkeypatch.setattr("winnow.fs.transaction.copy_path", note_copy)

    with pytest.raises(FileSystemOperationError) as caught:
        with FileSystemTransaction(backup=False) as txn:
            source = other_spelling(album) if respelled else album
            getattr(txn, operation)(source, album / place)

    assert_that(str(caught.value.context.details["error"])).contains("own subtree")
    # A move first sets aside what it would replace, but never copies the folder.
    assert_that(copied).is_equal_to([] if operation == "copy" else [album / place])
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_copying_a_folder_onto_a_broken_link_says_what_is_wrong(
    tmp_path: Path,
    album: Path,
) -> None:
    """The guard does not trip over a link that leads nowhere."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "nowhere" / "deep")

    with pytest.raises(FileSystemOperationError) as caught:
        with FileSystemTransaction(backup=False) as txn:
            txn.copy(album, link)

    details = str(caught.value.context.details["error"])
    assert_that(details).contains(os.strerror(errno.ENOTDIR))
    assert_that(link.is_symlink()).is_true()


def test_empty_file_does_not_pass_for_a_folder(tmp_path: Path) -> None:
    """Only the record of an empty file accepts an entry with another number."""
    folder = tmp_path / "folder"
    folder.mkdir()
    record = record_entry(folder)
    folder.rmdir()
    folder.write_bytes(b"")

    published = record.published_at(folder)

    assert_that(RecoveryLedger().recognizes(folder, published)).is_false()


def test_folder_that_cannot_be_removed_keeps_its_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Making folders writable is taken back if it does not help."""
    top = tmp_path / "top"
    (top / "inner").mkdir(parents=True)
    for folder, mode in ((top / "inner", 0o500), (top, 0o555)):
        folder.chmod(mode)
    seen: list[int] = []

    def refuse(path: Path) -> None:
        """Fail as for an entry that no mode makes removable."""
        seen.append(path.stat().st_mode & 0o777)
        raise PermissionError(errno.EPERM, "injected")

    monkeypatch.setattr(path_ops_module, "remove_tree", refuse)
    with pytest.raises(PermissionError):
        path_ops_module.remove_path(top)
    monkeypatch.undo()

    assert_that(seen).is_equal_to([0o555, 0o700])
    modes = [folder.stat().st_mode & 0o777 for folder in (top, top / "inner")]
    assert_that(modes).is_equal_to([0o555, 0o500])


@pytest.mark.parametrize("mode", [0o400, 0o000], ids=["listed", "closed"])
def test_read_only_folder_in_a_locked_folder_is_removed(
    tmp_path: Path,
    mode: int,
) -> None:
    """A folder that cannot be entered does not hide the ones inside.

    Args:
        tmp_path: Working directory.
        mode: Mode of the outer folder and of the innermost one.
    """
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o500)
    top = tmp_path / "top"
    inner = top / "inner"
    (inner / "last").mkdir(parents=True)
    (inner / "x").write_bytes(A)
    (inner / "last" / "y").write_bytes(B)
    (inner / "link").symlink_to(outside)
    for folder, locked in ((inner / "last", mode), (inner, 0o500), (top, mode)):
        folder.chmod(locked)

    path_ops_module.remove_path(top)

    assert_that(top.exists()).is_false()
    assert_that(outside.stat().st_mode & 0o777).is_equal_to(0o500)


def _calls_of(action: Callable[[], object]) -> int:
    """Return how many function calls an action makes."""
    calls = 0

    def count_call(_frame: FrameType, event: str, _argument: object) -> None:
        """Count calls of Python and built-in functions."""
        nonlocal calls
        calls += event in ("call", "c_call")

    previous = sys.getprofile()
    sys.setprofile(count_call)
    try:
        action()
    finally:
        sys.setprofile(previous)
    return calls


def _calls_for_a_replaced_chain(root: Path, depth: int) -> int:
    """Return the work of undoing a deep mkdir after all of it was replaced."""
    leaf = root.joinpath(*(["d"] * depth))
    root.mkdir()
    transaction = FileSystemTransaction()
    with transaction as txn:
        txn.mkdir(leaf)
        (root / "d").rename(root / "aside")
        leaf.mkdir(parents=True)
        calls = _calls_of(txn.rollback)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(transaction.logs[0].retained_paths).is_equal_to((root / "d",))
    return calls


def test_replaced_chain_of_folders_is_named_once(tmp_path: Path) -> None:
    """The work grows in line with the depth, and the outer folder is named."""
    few = _calls_for_a_replaced_chain(tmp_path / "few", 10)
    many = _calls_for_a_replaced_chain(tmp_path / "many", 40)

    assert_that(many / few).is_less_than(4.5)


def _calls_for_one_folder(root: Path, operation: str, entries: int) -> int:
    """Return the work of undoing a delete of each file in one placed folder."""
    source, target = root / "source", root / "target"
    source.mkdir(parents=True)
    for index in range(entries):
        (source / f"file-{index}").write_bytes(A)
    transaction = FileSystemTransaction(backup=True)
    with transaction as txn:
        getattr(txn, operation)(source, target)
        for index in range(entries):
            txn.delete(other_spelling(target / f"file-{index}"))
        calls = _calls_of(txn.rollback)
    assert_that(transaction.rollback_errors).is_empty()
    return calls


@pytest.mark.parametrize("operation", ["copy", "move"])
@devices
def test_undo_work_grows_in_line_with_the_entries_of_one_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    cross_device: bool,
) -> None:
    """Four times the respelled files take about four times the calls."""
    if cross_device:
        split_devices(monkeypatch)
    few = _calls_for_one_folder(tmp_path / "few", operation, 10)
    many = _calls_for_one_folder(tmp_path / "many", operation, 40)

    assert_that(many / few).is_less_than(4.5)


@pytest.mark.parametrize("place", ["copy", "backup"])
def test_foreign_companion_file_is_kept(
    tmp_path: Path,
    album: Path,
    place: str,
) -> None:
    """An AppleDouble-prefixed file added after a step is not deleted with it."""
    target = tmp_path / "target"
    foreign = b"\x00\x05\x16\x07" + C
    added: list[Path] = []

    def steps(txn: FileSystemTransaction) -> None:
        """Copy the folder and add a foreign companion to the copy or its backup."""
        txn.copy(album, target)
        if place == "copy":
            path = target / "._x"
        else:
            (backup,) = txn.delete(target / "sub").backups
            path = backup / "._y"
        path.write_bytes(foreign)
        added.append(path)

    transaction = abort_after(steps, backup=place == "backup")

    assert_that(added[0].read_bytes()).is_equal_to(foreign)
    assert_that(file_versions(tmp_path)).contains(A, B, foreign)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(target)


@pytest.mark.parametrize("operation", ["delete", "copy"])
@pytest.mark.parametrize("backup", [False, True], ids=["unbacked", "backed"])
def test_foreign_file_at_set_aside_name_is_not_restored(
    tmp_path: Path,
    operation: str,
    backup: bool,
) -> None:
    """A foreign file put at a set-aside private name stays there and is named."""
    target, new, aside = (tmp_path / name for name in ("x", "new", "aside"))
    target.write_bytes(A)
    new.write_bytes(B)
    staged_paths: list[Path] = []

    def steps(txn: FileSystemTransaction) -> None:
        """Set the file aside, move it away, and place another file at its name."""
        if operation == "delete":
            txn.delete(target)
        else:
            txn.copy(new, target)
        (staged,) = set_aside_files(tmp_path)
        staged.rename(aside)
        staged.write_bytes(C)
        staged_paths.append(staged)

    transaction = abort_after(steps, backup=backup)

    assert_that(staged_paths[0].read_bytes()).is_equal_to(C)
    if operation == "delete":
        assert_that(target.exists()).is_false()
    else:
        assert_that(target.read_bytes()).is_equal_to(B)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(staged_paths[0])
    if backup:
        assert_that(named_paths(transaction)).contains(*transaction.logs[0].backups)


@devices
def test_missing_folder_is_not_made_in_a_replaced_ancestor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """A missing child folder is not recreated inside a replacement parent."""
    parent = tmp_path / "in"
    child = parent / "child"
    out = tmp_path / "out"
    child.mkdir(parents=True)
    out.mkdir()
    (child / "x").write_bytes(A)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the file out and replace its grandparent without the child."""
        txn.move(child / "x", out / "x")
        parent.rename(tmp_path / "aside")
        parent.mkdir()

    transaction = abort_after(steps)

    assert_that(list(parent.iterdir())).is_empty()
    assert_that((out / "x").read_bytes()).is_equal_to(A)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(out / "x")


def test_backup_is_not_written_into_a_replaced_source_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing a cross-device move writes no backup into a replacement parent."""
    parent, out, other = (tmp_path / name for name in ("in", "out", "other"))
    album = parent / "album"
    (album / "sub").mkdir(parents=True)
    out.mkdir()
    (album / "x").write_bytes(A)
    (album / "sub" / "y").write_bytes(B)
    split_devices(monkeypatch)
    replacement: list[list[Path]] = []

    def steps(txn: FileSystemTransaction) -> None:
        """Move between devices, back up a child, and replace the source parent."""
        txn.move(album, out / "album")
        txn.delete(out / "album" / "x")
        shutil.copytree(parent, other)
        shutil.rmtree(parent)
        other.rename(parent)
        replacement.append(sorted(p.relative_to(parent) for p in parent.rglob("*")))

    transaction = abort_after(steps, backup=True)

    assert_that(list(parent.rglob(".winnow-backups"))).is_empty()
    assert_that(sorted(p.relative_to(parent) for p in parent.rglob("*"))).is_equal_to(
        replacement[0],
    )
    assert_that((out / "album" / "x").read_bytes()).is_equal_to(A)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(out / "album")


@pytest.mark.parametrize("ending", ["undo", "commit", "copy"])
def test_late_write_to_a_deleted_file_is_not_a_conflict(
    tmp_path: Path,
    ending: str,
) -> None:
    """A program that still has a deleted file open may write to it."""
    album, copy = tmp_path / "album", tmp_path / "copy"
    album.mkdir()
    (album / "x").write_bytes(A)

    def steps(txn: FileSystemTransaction) -> None:
        """Delete the file, write to it through an open handle, copy its folder."""
        with (album / "x").open("ab") as handle:
            txn.delete(album / "x")
            handle.write(B)
        if ending == "copy":
            txn.copy(album, copy)

    if ending == "undo":
        transaction = abort_after(steps)
        assert_that(transaction.rollback_errors).is_empty()
        assert_that((album / "x").read_bytes()).is_equal_to(A + B)
    else:
        with FileSystemTransaction(backup=False) as txn:
            steps(txn)
        assert_that(file_versions(tmp_path)).is_empty()
    assert_that(set_aside_files(tmp_path)).is_empty()


@devices
@pytest.mark.parametrize("replaced", [False, True], ids=["new", "replaced"])
def test_source_returns_when_the_target_drive_is_gone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    replaced: bool,
) -> None:
    """Nothing is left at the target, so its folder does not hold up the source."""
    source, drive = tmp_path / "x", tmp_path / "drive"
    source.write_bytes(A)
    drive.mkdir()
    if replaced:
        (drive / "x").write_bytes(B)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the file to the drive, which then disappears."""
        txn.move(source, drive / "x")
        shutil.rmtree(drive)

    transaction = abort_after(steps)

    # A plain rename took the only copy along; a copied source is still there.
    assert_that(source.exists()).is_equal_to(cross_device)
    assert_that(transaction.rollback_errors).is_length(
        0 if cross_device and not replaced else 1,
    )
    assert_that(set_aside_files(tmp_path)).is_empty()


def test_source_returns_when_the_target_drive_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A drive that only gives errors is reported, and the source is back."""
    source, drive = tmp_path / "x", tmp_path / "drive"
    source.write_bytes(A)
    drive.mkdir()
    split_devices(monkeypatch)
    real_lstat = Path.lstat

    def failing(path: Path) -> os.stat_result:
        """Fail for the drive and everything on it."""
        if drive in (path, *path.parents):
            raise OSError(errno.EIO, "drive failed", str(path))
        return real_lstat(path)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the file to the drive, which then fails."""
        txn.move(source, drive / "x")
        monkeypatch.setattr(Path, "lstat", failing)

    transaction = abort_after(steps)

    assert_that(source.read_bytes()).is_equal_to(A)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(drive / "x")


def test_unchecked_content_is_not_put_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One read error at the check is enough to leave the target as it is."""
    source, drive = tmp_path / "x", tmp_path / "drive"
    source.write_bytes(A)
    drive.mkdir()
    (drive / "x").write_bytes(B)
    split_devices(monkeypatch)
    real_lstat, failures = Path.lstat, [errno.EIO]
    staged: list[Path] = []

    def failing(path: Path) -> os.stat_result:
        """Fail the first look at the set-aside file."""
        if path in staged and failures:
            raise OSError(failures.pop(), "read failed", str(path))
        return real_lstat(path)

    def steps(txn: FileSystemTransaction) -> None:
        """Replace a file, then swap what was set aside for it."""
        txn.move(source, drive / "x")
        (hidden,) = set_aside_files(drive)
        hidden.unlink()
        hidden.write_bytes(C)
        (drive / "x").unlink()
        staged.append(hidden)
        monkeypatch.setattr(Path, "lstat", failing)

    transaction = abort_after(steps)

    assert_that(source.read_bytes()).is_equal_to(A)
    assert_that((drive / "x").exists()).is_false()
    assert_that(staged[0].read_bytes()).is_equal_to(C)
    assert_that(named_paths(transaction)).contains(staged[0])


@pytest.mark.parametrize(
    ("length", "supported", "known", "expected"),
    [
        pytest.param(36, 0, 0x4000, True, id="without-extended-attributes"),
        pytest.param(36, 0x4000, 0x4000, False, id="with-extended-attributes"),
        pytest.param(36, 0, 0, False, id="not-known"),
        pytest.param(20, 0, 0x4000, False, id="short-reply"),
    ],
)
def test_volume_answer_decides_who_makes_companion_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    length: int,
    supported: int,
    known: int,
    expected: bool,
) -> None:
    """macOS makes them only where a volume says it has no extended attributes."""

    def answer(_path: bytes, _wanted: bytes, reply: Any, *_: int) -> int:
        """Reply like ``getattrlist``: length, four capabilities, four valid masks."""
        reply.raw = struct.pack("=9I", length, 1, supported, 0, 0, 1, known, 0, 0)
        return 0

    monkeypatch.setattr("winnow.fs._compare._GETATTRLIST", answer)
    (tmp_path / "x").write_bytes(A)
    companion = tmp_path / "._x"
    companion.write_bytes(b"\x00\x05\x16\x07")

    assert_that(is_companion(companion)).is_equal_to(expected)


@pytest.mark.skipif(sys.platform != "darwin", reason="asks a macOS volume")
def test_the_system_volume_makes_no_companion_files(tmp_path: Path) -> None:
    """The real call answers for APFS, which has extended attributes."""
    (tmp_path / "x").write_bytes(A)
    companion = tmp_path / "._x"
    companion.write_bytes(b"\x00\x05\x16\x07")

    assert_that(is_companion(companion)).is_false()


def test_unknown_volume_capability_keeps_companion_file(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the volume cannot be asked, a companion counts as ordinary."""
    monkeypatch.setattr("winnow.fs._compare._GETATTRLIST", lambda *_: -1)
    target = tmp_path / "target"
    foreign = b"\x00\x05\x16\x07" + C

    def steps(txn: FileSystemTransaction) -> None:
        """Copy the folder and add an AppleDouble-prefixed file."""
        txn.copy(album, target)
        (target / "._x").write_bytes(foreign)

    transaction = abort_after(steps)

    assert_that((target / "._x").read_bytes()).is_equal_to(foreign)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(named_paths(transaction)).contains(target)


@devices
def test_parent_moved_by_a_later_step_is_recognized_on_undo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """A recorded parent moved by a later step returns cleanly before its child."""
    parent, out, elsewhere = (tmp_path / name for name in ("in", "out", "elsewhere"))
    child = parent / "child"
    child.mkdir(parents=True)
    out.mkdir()
    elsewhere.mkdir()
    (child / "x").write_bytes(A)
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move a child out, then move its grandparent in the same batch."""
        txn.move(child / "x", out / "x")
        txn.move(parent, elsewhere / "in")

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_remade_ancestor_is_recognized_for_sibling_subfolders(tmp_path: Path) -> None:
    """Missing sibling folders return below an ancestor remade by an earlier undo."""
    parent, out = tmp_path / "in", tmp_path / "out"
    (parent / "a").mkdir(parents=True)
    (parent / "b").mkdir(parents=True)
    out.mkdir()
    (parent / "a" / "x").write_bytes(A)
    (parent / "b" / "y").write_bytes(B)
    before = describe_tree(tmp_path)

    def steps(txn: FileSystemTransaction) -> None:
        """Move files out of two sibling folders and remove their shared parent."""
        txn.move(parent / "a" / "x", out / "x")
        txn.move(parent / "b" / "y", out / "y")
        shutil.rmtree(parent)

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
