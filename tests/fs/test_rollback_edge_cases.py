"""Undo of steps in awkward places: other spellings, links, read-only folders."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    abort_after,
    describe_tree,
    file_versions,
    named_paths,
    other_spelling,
    refuse_hard_links,
    split_devices,
)
from winnow.fs import (
    FileSystemOperationError,
    FileSystemTransaction,
    OperationStatus,
    _exclusive_rename,
)
from winnow.fs import _recovery as recovery_module

A = b"VERSION-A"
B = b"VERSION-B"
C = b"VERSION-C"

devices = pytest.mark.parametrize("cross_device", [False, True], ids=["one", "two"])


def _named_versions(transaction: FileSystemTransaction) -> list[bytes]:
    """Return the bytes of every file that the logs and errors name."""
    return [path.read_bytes() for path in named_paths(transaction) if path.is_file()]


@pytest.fixture
def album(tmp_path: Path) -> Path:
    """Return a folder that holds a file and a folder with a file."""
    folder = tmp_path / "album"
    (folder / "sub").mkdir(parents=True)
    (folder / "x").write_bytes(A)
    (folder / "sub" / "y").write_bytes(B)
    return folder


@pytest.mark.parametrize("operation", ["copy", "move"])
@pytest.mark.parametrize(
    "change", ["edited", "replaced", "beside", "inside", "replaced-inside"]
)
@devices
def test_changed_backup_inside_a_folder_is_not_removed_with_it(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    change: str,
    cross_device: bool,
) -> None:
    """Only a backup that is as the step wrote it goes away with a folder."""
    target = tmp_path / "target"
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Put the folder in place, back up a child, and touch the backup."""
        getattr(txn, operation)(album, target)
        child = "sub" if change.endswith("inside") else "x"
        (backup,) = txn.delete(target / child).backups
        if change == "edited":
            backup.write_bytes(C)
        elif change.startswith("replaced"):
            _replace_by_twin(backup / "y" if backup.is_dir() else backup, C)
        else:
            (backup if change == "inside" else backup.parent).joinpath(
                "new",
            ).write_bytes(C)

    transaction = abort_after(steps, backup=True)

    assert_that(file_versions(tmp_path)).contains(A, B, C)
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(transaction.logs[0].status).is_equal_to(OperationStatus.APPLIED)
    assert_that(transaction.logs[0].retained_paths).contains(target)
    for path in transaction.logs[1].backups:
        assert_that(os.path.lexists(path)).is_true()


@pytest.mark.parametrize("operation", ["copy", "move"])
@pytest.mark.parametrize("later", ["delete", "copy", "move", "delete-folder"])
@pytest.mark.parametrize("backup", [False, True], ids=["unbacked", "backed"])
@devices
def test_other_spelling_of_a_name_is_not_a_change(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    later: str,
    backup: bool,
    cross_device: bool,
) -> None:
    """A later step may reach a file by any name that the volume accepts."""
    (album / "sub" / "é").write_bytes(C)
    (tmp_path / "new").write_bytes(C)
    target = tmp_path / "target"
    before = describe_tree(tmp_path, any_spelling=True)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Put the folder in place and change it through other spellings."""
        getattr(txn, operation)(album, target)
        if later == "delete-folder":
            txn.delete(target / "sub" / "y")
            txn.delete(other_spelling(target / "sub"))
            return
        for name in ("x", "sub/é"):
            path = other_spelling(target / name)
            if later == "delete":
                txn.delete(path)
            elif later == "copy":
                txn.copy(tmp_path / "new", path)
            else:
                txn.move(path, tmp_path / "away")

    transaction = abort_after(steps, backup=backup)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path, any_spelling=True)).is_equal_to(before)


def test_copy_is_undone_when_its_source_was_restored_under_another_spelling(
    tmp_path: Path,
    album: Path,
) -> None:
    """The original counts as the same folder, however its names are spelled."""
    before = describe_tree(tmp_path, any_spelling=True)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy a folder and delete a file of the original."""
        txn.copy(album, tmp_path / "target")
        txn.delete(other_spelling(album / "x"))

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path, any_spelling=True)).is_equal_to(before)


@pytest.mark.parametrize("operation", ["copy", "move"])
def test_folder_does_not_go_into_itself_under_another_spelling(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """The guard against recursion knows the folder by any of its names."""
    before = describe_tree(tmp_path)
    split_devices(monkeypatch)

    with pytest.raises(FileSystemOperationError) as caught:
        with FileSystemTransaction(backup=False) as txn:
            getattr(txn, operation)(other_spelling(album), album / "sub" / "new")

    # The recursion fails as well in the end, but only when a name is too long.
    assert_that(str(caught.value.context.details["error"])).contains("own subtree")
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("operation", ["copy", "copy-over", "delete", "move"])
@pytest.mark.parametrize("backup", [False, True], ids=["unbacked", "backed"])
@devices
def test_read_only_folder_is_restored(
    tmp_path: Path,
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    backup: bool,
    cross_device: bool,
) -> None:
    """A folder that nothing can be written into is undone like any other."""
    (tmp_path / "new").write_bytes(C)
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)
    for folder in (album / "sub", album):
        folder.chmod(0o555)

    def steps(txn: FileSystemTransaction) -> None:
        """Apply the operation to the read-only folder."""
        if operation == "copy":
            txn.copy(album, tmp_path / "target")
        elif operation == "copy-over":
            txn.copy(tmp_path / "new", album)
        elif operation == "delete":
            txn.delete(album)
        else:
            txn.move(album, tmp_path / "target")

    transaction = abort_after(steps, backup=backup)
    modes = [folder.stat().st_mode & 0o777 for folder in (album, album / "sub")]
    for folder in (path for path in tmp_path.rglob("*") if path.is_dir()):
        folder.chmod(0o755)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(modes).is_equal_to([0o555, 0o555])


@pytest.mark.parametrize("operation", ["copy", "delete", "move", "mkdir"])
@pytest.mark.parametrize("change", ["repointed", "removed"])
def test_link_to_the_folder_may_change_before_the_undo(
    tmp_path: Path,
    operation: str,
    change: str,
) -> None:
    """The undo works in the folder the link led to when the step ran."""
    real, other, link = (tmp_path / name for name in ("real", "other", "link"))
    real.mkdir()
    other.mkdir()
    (real / "x").write_bytes(A)
    (tmp_path / "new").write_bytes(B)
    before = describe_tree(tmp_path)
    link.symlink_to(real)

    def steps(txn: FileSystemTransaction) -> None:
        """Work through the link and then change it."""
        if operation == "copy":
            txn.copy(tmp_path / "new", link / "x")
        elif operation == "delete":
            txn.delete(link / "x")
        elif operation == "move":
            txn.move(link / "x", tmp_path / "moved")
        else:
            txn.mkdir(link / "made" / "deep")
        link.unlink()
        if change == "repointed":
            link.symlink_to(other)

    transaction = abort_after(steps)

    link.unlink(missing_ok=True)
    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("operation", ["copy", "delete", "move"])
@pytest.mark.parametrize("leads_to", ["elsewhere", "moved"])
def test_nothing_is_restored_through_a_link_that_replaced_the_folder(
    tmp_path: Path,
    operation: str,
    leads_to: str,
) -> None:
    """What cannot return to its own folder stays where it is and is named."""
    folder, moved, other = (tmp_path / name for name in ("in", "moved", "other"))
    folder.mkdir()
    other.mkdir()
    (folder / "x").write_bytes(A)
    (tmp_path / "new").write_bytes(B)

    def steps(txn: FileSystemTransaction) -> None:
        """Apply the operation, move its folder away, and leave a link."""
        if operation == "copy":
            txn.copy(tmp_path / "new", folder / "x")
        elif operation == "delete":
            txn.delete(folder / "x")
        else:
            txn.move(folder / "x", tmp_path / "out")
        folder.rename(moved)
        folder.symlink_to(moved if leads_to == "moved" else other)

    transaction = abort_after(steps)

    assert_that(list(other.iterdir())).is_empty()
    assert_that(file_versions(tmp_path)).contains(A, B)
    assert_that(transaction.rollback_errors).is_length(1)
    if operation == "move" or leads_to == "moved":
        assert_that(_named_versions(transaction)).contains(A)


def test_folder_removed_by_another_program_is_made_again(tmp_path: Path) -> None:
    """Several moved files return to a folder that is gone meanwhile."""
    folder, out = tmp_path / "in", tmp_path / "out"
    folder.mkdir()
    out.mkdir()
    for name in ("x", "y"):
        (folder / name).write_bytes(A)
    before = describe_tree(tmp_path)

    def steps(txn: FileSystemTransaction) -> None:
        """Move everything out of a folder that is then removed."""
        for name in ("x", "y"):
            txn.move(folder / name, out / name)
        folder.rmdir()

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def _write_late(
    monkeypatch: pytest.MonkeyPatch,
    is_target: Callable[[Path], bool],
    *,
    fails: bool = False,
) -> None:
    """Write into a placeholder right before it is renamed onto or removed."""
    working_replace, working_unlink = Path.replace, Path.unlink

    def replace(self: Path, target: str | Path) -> Path:
        """Write to the target after its last check, or fail to rename."""
        if is_target(Path(target)):
            if fails:
                raise OSError(errno.EIO, "injected")
            Path(target).write_bytes(C)
        return working_replace(self, target)

    def unlink(self: Path, missing_ok: bool = False) -> None:
        """Write to the placeholder after its last check."""
        if fails and is_target(self):
            self.write_bytes(C)
        working_unlink(self, missing_ok=missing_ok)

    refuse_hard_links(monkeypatch)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(Path, "unlink", unlink)


@pytest.fixture
def contested(tmp_path: Path) -> Path:
    """Return a file that a test deletes in a transaction."""
    path = tmp_path / "x"
    path.write_bytes(A)
    return path


def test_bytes_written_before_a_placeholder_is_removed_are_saved(
    tmp_path: Path,
    contested: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rename that fails does not cost what was written meanwhile."""

    def steps(txn: FileSystemTransaction) -> None:
        """Delete the file and let its return fail."""
        txn.delete(contested)
        _write_late(monkeypatch, lambda path: path == contested, fails=True)

    transaction = abort_after(steps)

    assert_that(file_versions(tmp_path)).contains(A, C)
    assert_that(_named_versions(transaction)).contains(A, C)


@pytest.mark.parametrize("moment", ["before-check", "after-check"])
def test_bytes_written_to_a_private_name_are_named(
    tmp_path: Path,
    contested: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    """A write into the private placeholder of a copy is reported."""
    (tmp_path / "new").write_bytes(B)
    private = recovery_module._RECOVERY_SUFFIX
    is_untouched, written = recovery_module._is_untouched, list[Path]()

    def write_then_check(path: Path, placeholder: os.stat_result) -> bool:
        """Write to the first private placeholder before it is checked."""
        if path.suffix == private and not written:
            written.append(path)
            path.write_bytes(C)
        return is_untouched(path, placeholder)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy over the file and prepare the late write."""
        txn.copy(tmp_path / "new", contested)
        if moment == "before-check":
            monkeypatch.setattr(recovery_module, "_is_untouched", write_then_check)
        else:
            _write_late(monkeypatch, lambda path: path.suffix == private)

    transaction = abort_after(steps)

    assert_that(file_versions(tmp_path)).contains(A, B, C)
    assert_that(_named_versions(transaction)).contains(C)


@pytest.mark.parametrize("trouble", ["disk-full", "cannot-open"])
def test_late_bytes_that_cannot_be_saved_are_reported_as_lost(
    tmp_path: Path,
    contested: Path,
    monkeypatch: pytest.MonkeyPatch,
    trouble: str,
) -> None:
    """The report says where bytes were lost and names what was kept of them."""

    def fill_disk(source: BinaryIO, target: BinaryIO) -> None:
        """Write a part and run out of space."""
        target.write(source.read(3))
        raise OSError(errno.ENOSPC, "injected")

    working_open = os.open

    def refuse_open(path: Path, *args: Any, **kwargs: Any) -> int:
        """Refuse to make the file that would hold the bytes."""
        if Path(path).suffix == ".rec":
            raise OSError(errno.ENOSPC, "injected")
        return working_open(path, *args, **kwargs)

    def steps(txn: FileSystemTransaction) -> None:
        """Delete the file and let saving a late write fail."""
        txn.delete(contested)
        _write_late(monkeypatch, lambda path: path == contested)
        if trouble == "disk-full":
            monkeypatch.setattr(shutil, "copyfileobj", fill_disk)
        else:
            monkeypatch.setattr(os, "open", refuse_open)

    transaction = abort_after(steps)
    monkeypatch.undo()

    (error,) = transaction.rollback_errors
    assert_that(str(error)).contains("lost", str(contested))
    assert_that(contested.read_bytes()).is_equal_to(A)
    assert_that(named_paths(transaction)).contains(contested)
    if trouble == "disk-full":
        assert_that(_named_versions(transaction)).contains(C[:3])


def test_late_bytes_skip_a_private_name_in_use(
    tmp_path: Path,
    contested: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Late bytes go to the next free name, readable by nobody else."""
    names = iter(["taken", "free"])
    taken = tmp_path / ".x.taken.rec"
    taken.write_bytes(B)

    def steps(txn: FileSystemTransaction) -> None:
        """Delete the file and prepare the write and the names."""
        txn.delete(contested)
        _write_late(monkeypatch, lambda path: path == contested)
        monkeypatch.setattr(
            recovery_module,
            "private_name",
            lambda path, end: path.with_name(f".{path.name}.{next(names)}{end}"),
        )

    transaction = abort_after(steps)

    assert_that(taken.read_bytes()).is_equal_to(B)
    saved = tmp_path / ".x.free.rec"
    assert_that(saved.read_bytes()).is_equal_to(C)
    assert_that(saved.stat().st_mode & 0o777).is_equal_to(0o600)
    assert_that(_named_versions(transaction)).contains(C)


def _replace_by_twin(path: Path, content: bytes) -> None:
    """Replace a file by another one of equal size and modification time."""
    info = path.stat()
    other = path.with_name("other")
    other.write_bytes(content)
    os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
    os.replace(other, path)


def test_empty_file_of_another_program_is_not_taken_for_the_copy(
    tmp_path: Path,
) -> None:
    """Where files keep their number, an empty one is recognized by it too."""
    (tmp_path / "a").write_bytes(b"")
    kept: list[int] = []

    def steps(txn: FileSystemTransaction) -> None:
        """Copy an empty file and replace the copy."""
        txn.copy(tmp_path / "a", tmp_path / "b")
        _replace_by_twin(tmp_path / "b", b"")
        kept.append((tmp_path / "b").stat().st_ino)

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_length(1)
    assert_that((tmp_path / "b").stat().st_ino).is_equal_to(kept[0])


def _renumber_empty_files(monkeypatch: pytest.MonkeyPatch) -> list[BinaryIO]:
    """Give an empty file a new inode number on every rename, as exFAT does.

    Returns:
        Open handles that keep the old numbers from being used again.
    """
    working_replace = Path.replace
    working_exclusive = _exclusive_rename.rename_exclusive
    exchange = _exclusive_rename.exchange
    keep_numbers: list[BinaryIO] = []

    def renumber_empty(path: Path) -> None:
        """An open handle keeps the old number from being used again."""
        if path.is_file() and not path.is_symlink() and not path.stat().st_size:
            keep_numbers.append(path.open("rb"))
            _replace_by_twin(path, b"")

    def renumber(self: Path, target: str | Path) -> Path:
        """Rename, and give an empty file a new inode number."""
        moved = working_replace(self, target)
        renumber_empty(moved)
        return moved

    def renumber_exclusive(source: Path, destination: Path) -> None:
        """Exclusively rename, and give an empty file a new inode number."""
        working_exclusive(source, destination)
        renumber_empty(destination)

    def renumber_exchange(source: Path, destination: Path) -> bool:
        """An exchange renames both empty entries."""
        if not exchange(source, destination):
            return False
        renumber_empty(source)
        renumber_empty(destination)
        return True

    monkeypatch.setattr(Path, "replace", renumber)
    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", renumber_exclusive)
    monkeypatch.setattr(_exclusive_rename, "exchange", renumber_exchange)
    return keep_numbers


@pytest.mark.parametrize("backup", [False, True], ids=["unbacked", "backed"])
@devices
def test_empty_files_that_get_a_new_number_on_a_rename_are_undone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    cross_device: bool,
) -> None:
    """Every step on an empty file is undone on a volume such as exFAT."""
    folder = tmp_path / "folder"
    folder.mkdir()
    for path in (tmp_path / "a", tmp_path / "b", folder / "x", folder / "y"):
        path.write_bytes(b"")
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy, move and delete empty files, also inside a copied folder."""
        txn.copy(tmp_path / "a", tmp_path / "b")
        txn.move(tmp_path / "b", tmp_path / "c")
        txn.copy(folder, tmp_path / "copied")
        txn.move(tmp_path / "copied", tmp_path / "moved")
        txn.delete(tmp_path / "moved" / "x")
        txn.move(tmp_path / "a", tmp_path / "moved" / "y")

    refuse_hard_links(monkeypatch)
    keep_numbers = _renumber_empty_files(monkeypatch)
    transaction = abort_after(steps, backup=backup)
    for handle in keep_numbers:
        handle.close()

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_replaced_staged_file_does_not_pass_for_the_original(tmp_path: Path) -> None:
    """A file that took a private name is not moved on as the user's file.

    On Linux it can get the number of the user's file once that is gone, and would
    pass for it (#569). The open handle keeps the number from being used again.
    """
    first, last, new = (tmp_path / name for name in ("a", "b", "new"))
    first.write_bytes(A)
    new.write_bytes(B)

    def steps(txn: FileSystemTransaction) -> None:
        """Move, copy over the moved file, and replace what was set aside."""
        txn.move(first, last)
        txn.copy(new, last)
        (staged,) = tmp_path.glob(".b.*.tmp")
        _replace_by_twin(staged, C)

    with first.open("rb"):
        transaction = abort_after(steps)

    assert_that(first.exists()).is_false()
    assert_that(_named_versions(transaction)).contains(C)


def test_failed_mkdir_removes_the_folders_it_made(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parent made before the failure does not stay behind."""
    working_mkdir = Path.mkdir

    def mkdir(self: Path, *args: Any, **kwargs: Any) -> None:
        """Refuse to make the inner folder."""
        if self.name == "d2":
            raise OSError(errno.ENOSPC, "injected")
        working_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)

    with pytest.raises(FileSystemOperationError):
        with FileSystemTransaction() as txn:
            txn.mkdir(tmp_path / "d1" / "d2")

    assert_that(list(tmp_path.iterdir())).is_empty()


def test_conflict_in_a_deep_mkdir_names_one_path(tmp_path: Path) -> None:
    """The deepest folder that has to stay says that its parents stay too."""
    leaf = tmp_path.joinpath(*"abcdef")

    def steps(txn: FileSystemTransaction) -> None:
        """Make nested folders and fill the inner one."""
        txn.mkdir(leaf)
        (leaf / "x").write_bytes(C)

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(transaction.logs[0].retained_paths).is_equal_to((leaf,))
