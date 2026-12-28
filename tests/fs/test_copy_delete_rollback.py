"""Byte-level tests that undoing a copy or a delete never loses a newer file."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    abort_after,
    before_mutation,
    describe_tree,
    file_versions,
    named_paths,
    split_devices,
)
from winnow.fs import (
    FileSystemOperationError,
    FileSystemTransaction,
    OperationStatus,
)
from winnow.fs import _recovery as recovery_module

A = b"VERSION-A"
B = b"VERSION-B"
C = b"VERSION-C"

backup_modes = pytest.mark.parametrize(
    "backup",
    [False, True],
    ids=["unbacked", "backed"],
)
operations = pytest.mark.parametrize("operation", ["copy", "delete"])


def _apply(txn: FileSystemTransaction, operation: str, root: Path) -> Path:
    """Copy a over b, or delete a, and return the path the undo restores."""
    if operation == "copy":
        txn.copy(root / "a", root / "b")
        return root / "b"
    txn.delete(root / "a")
    return root / "a"


def _write_version(path: Path, content: bytes, *, folder: bool) -> None:
    """Write a file, or a folder that holds one."""
    if folder:
        path.mkdir(exist_ok=True)
        path /= "x"
    path.write_bytes(content)


def _replace_unnoticed(path: Path, content: bytes) -> None:
    """Replace a file by another one of equal size and modification time."""
    info = path.stat()
    assert_that(content).is_length(info.st_size)
    other = path.with_name("other")
    other.write_bytes(content)
    os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
    other.replace(path)


def _assert_conflict(transaction: FileSystemTransaction, step: int) -> None:
    """Check that a step reports its conflict and names only existing paths."""
    log = transaction.logs[step]
    assert_that(transaction.rollback_errors).is_not_empty()
    assert_that(log.status).is_equal_to(OperationStatus.APPLIED)
    assert_that(log.retained_paths).is_not_empty()
    for path in (*named_paths(transaction), *log.backups):
        assert_that(os.path.lexists(path)).described_as(str(path)).is_true()


@pytest.fixture
def pair(tmp_path: Path) -> Path:
    """Return a folder that holds the files a and b."""
    (tmp_path / "a").write_bytes(A)
    (tmp_path / "b").write_bytes(B)
    return tmp_path


@backup_modes
@operations
@pytest.mark.parametrize("change", ["edit", "swap", "unnoticed", "folder", "link"])
def test_new_occupant_stays_and_every_version_is_named(
    pair: Path,
    backup: bool,
    operation: str,
    change: str,
) -> None:
    """Whatever occupies the path at the undo stays, and the rest is named."""

    def steps(txn: FileSystemTransaction) -> None:
        """Apply the operation and put something else at its path."""
        path = _apply(txn, operation, pair)
        if change == "unnoticed" and operation == "copy":
            _replace_unnoticed(path, C)
            return
        if change != "edit":
            path.unlink(missing_ok=True)
        if change == "folder":
            path.mkdir()
            path /= "inside"
        if change == "link":
            (pair / "elsewhere").write_bytes(C)
            path.symlink_to("elsewhere")
        else:
            path.write_bytes(C)

    transaction = abort_after(steps, backup=backup)

    occupied = pair / ("b" if operation == "copy" else "a")
    if change == "folder":
        occupied /= "inside"
    assert_that(occupied.read_bytes()).is_equal_to(C)
    assert_that(occupied.is_symlink()).is_equal_to(change == "link")
    assert_that(file_versions(pair)).contains(A, B, C)
    _assert_conflict(transaction, 0)
    displaced = B if operation == "copy" else A
    named = [path for path in named_paths(transaction) if path.is_file()]
    assert_that([path.read_bytes() for path in named]).contains(displaced)


@backup_modes
@operations
@pytest.mark.parametrize("kind", ["file", "empty", "folder", "link"])
@pytest.mark.parametrize("hard_links", [True, False], ids=["links", "no-links"])
def test_uncontested_undo_restores_the_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    operation: str,
    kind: str,
    hard_links: bool,
) -> None:
    """Without interference the tree is as before and no error is reported."""
    for name in ("a", "b"):
        path = tmp_path / name
        if kind == "folder":
            (path / "sub").mkdir(parents=True)
            (path / "sub" / "x").write_bytes(name.encode())
        elif kind == "link":
            path.symlink_to(f"target-of-{name}")
        else:
            path.write_bytes(b"" if kind == "empty" else name.encode())
    (tmp_path / "sibling").write_bytes(C)
    before = describe_tree(tmp_path)

    def unsupported(*args: object, **kwargs: object) -> None:
        """Reject hard links as exFAT does."""
        raise OSError(errno.ENOTSUP, "not supported")

    if not hard_links:
        monkeypatch.setattr(os, "link", unsupported)

    transaction = abort_after(
        lambda txn: _apply(txn, operation, tmp_path),
        backup=backup,
    )

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(transaction.logs[0].status).is_equal_to(OperationStatus.ROLLED_BACK)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    for path in transaction.logs[0].backups:
        assert_that(os.path.lexists(path)).is_true()


@pytest.mark.parametrize("source", ["b", "b/x", "b/sub", "alias/x"])
def test_uncontested_undo_of_a_copy_that_replaced_its_own_source(
    tmp_path: Path,
    source: str,
) -> None:
    """The copied entry is found where the copy itself moved it."""
    target = tmp_path / "b"
    if source == "b":
        target.write_bytes(A)
    else:
        (target / "sub").mkdir(parents=True)
        (target / "x").write_bytes(A)
        (target / "sub" / "y").write_bytes(B)
        (tmp_path / "alias").symlink_to(target)
    before = describe_tree(tmp_path)

    transaction = abort_after(lambda txn: txn.copy(tmp_path / source, target))

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@backup_modes
def test_unrelated_steps_are_undone_around_a_conflict(
    pair: Path,
    backup: bool,
) -> None:
    """A conflict in one step does not stop the steps before and after it."""
    before = describe_tree(pair)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy, delete and copy again, with a write to the deleted path."""
        txn.copy(pair / "a", pair / "first")
        txn.delete(pair / "b")
        txn.copy(pair / "a", pair / "last")
        (pair / "b").write_bytes(C)

    transaction = abort_after(steps, backup=backup)

    assert_that([log.status for log in transaction.logs]).is_equal_to(
        [
            OperationStatus.ROLLED_BACK,
            OperationStatus.APPLIED,
            OperationStatus.ROLLED_BACK,
        ],
    )
    _assert_conflict(transaction, 1)
    after = describe_tree(pair)
    (kept,) = [name for name in after if name not in before]
    assert_that(after.pop(kept)).is_equal_to(B)
    assert_that(after).is_equal_to({**before, "b": C})


@backup_modes
@pytest.mark.parametrize("same_bytes", [False, True], ids=["other", "equal"])
@pytest.mark.parametrize("overwritten", [False, True], ids=["new", "overwritten"])
def test_copy_is_not_undone_through_a_link_to_another_folder(
    tmp_path: Path,
    backup: bool,
    same_bytes: bool,
    overwritten: bool,
) -> None:
    """A folder replaced by a link does not lead the undo to a user's file."""
    original, folder = tmp_path / "t.jpg", tmp_path / "A"
    album = tmp_path / "album"
    original.write_bytes(A)
    folder.mkdir()
    album.mkdir()
    if same_bytes:
        shutil.copy2(original, album / "x.jpg")
    else:
        (album / "x.jpg").write_bytes(C)
    if overwritten:
        (folder / "x.jpg").write_bytes(B)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy into a folder, move it away, and link its name elsewhere."""
        txn.copy(original, folder / "x.jpg")
        txn.move(folder, tmp_path / "B")
        folder.symlink_to(album)

    transaction = abort_after(steps, backup=backup)

    assert_that((album / "x.jpg").read_bytes()).is_equal_to(A if same_bytes else C)
    assert_that(describe_tree(album)).is_length(1)
    assert_that(folder.is_symlink()).is_true()
    if overwritten:
        assert_that(file_versions(tmp_path)).contains(B)
    _assert_conflict(transaction, 0)


@pytest.mark.parametrize("operation", ["copy", "mkdir"])
@pytest.mark.parametrize("new_parent", ["link", "folder", "link-to-moved", "gone"])
def test_undo_needs_the_folder_it_worked_in(
    tmp_path: Path,
    operation: str,
    new_parent: str,
) -> None:
    """Nothing is removed in a folder that took the place of the original."""
    (tmp_path / "t").write_bytes(A)
    folder, other = tmp_path / "A", tmp_path / "other"
    folder.mkdir()

    def make(root: Path) -> None:
        """Create what the operation created, in another folder."""
        root.mkdir()
        if operation == "copy":
            shutil.copy2(tmp_path / "t", root / "x")
        else:
            (root / "x").mkdir()

    def steps(txn: FileSystemTransaction) -> None:
        """Apply the operation in a folder and swap that folder."""
        if operation == "copy":
            txn.copy(tmp_path / "t", folder / "x")
        else:
            txn.mkdir(folder / "x")
        folder.rename(tmp_path / "B")
        if new_parent == "folder":
            make(folder)
        elif new_parent == "link":
            make(other)
            folder.symlink_to(other)
        elif new_parent == "link-to-moved":
            folder.symlink_to(tmp_path / "B")

    transaction = abort_after(steps)

    assert_that((tmp_path / "B" / "x").exists()).is_true()
    assert_that((folder / "x").exists()).is_equal_to(new_parent != "gone")
    assert_that(transaction.rollback_errors).is_length(1)
    assert_that(transaction.logs[0].status).is_equal_to(OperationStatus.APPLIED)


@pytest.mark.parametrize("change", ["filled", "swapped", "removed"])
def test_undo_of_a_mkdir_removes_only_its_own_empty_folders(
    tmp_path: Path,
    change: str,
) -> None:
    """A folder that was filled or replaced stays, one that is gone is fine."""
    top, leaf = tmp_path / "top", tmp_path / "top" / "leaf"

    def steps(txn: FileSystemTransaction) -> None:
        """Create nested folders and change the inner one."""
        txn.mkdir(leaf)
        if change == "filled":
            (leaf / "x").write_bytes(C)
        else:
            leaf.rename(tmp_path / "aside")
        if change == "swapped":
            leaf.mkdir()

    transaction = abort_after(steps)

    if change == "removed":
        assert_that(transaction.rollback_errors).is_empty()
        assert_that(top.exists()).is_false()
        return
    assert_that(leaf.is_dir()).is_true()
    _assert_conflict(transaction, 0)


@backup_modes
def test_replacement_after_a_move_is_not_taken_for_the_copy(
    tmp_path: Path,
    backup: bool,
) -> None:
    """Equal size and modification time do not make it the same file."""
    original, first, last = (tmp_path / name for name in ("t", "A", "B"))
    original.write_bytes(A)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy a file, move the copy, and replace it unnoticed."""
        txn.copy(original, first)
        txn.move(first, last)
        _replace_unnoticed(last, C)

    transaction = abort_after(steps, backup=backup)

    assert_that(last.read_bytes()).is_equal_to(C)
    assert_that(original.read_bytes()).is_equal_to(A)
    _assert_conflict(transaction, 1)


def test_edit_that_keeps_size_and_time_is_not_removed(pair: Path) -> None:
    """An in-place write within one clock tick is found by comparing bytes."""

    def steps(txn: FileSystemTransaction) -> None:
        """Edit the copy without a trace in its metadata."""
        path = _apply(txn, "copy", pair)
        info = path.stat()
        path.write_bytes(C)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

    transaction = abort_after(steps)

    assert_that((pair / "b").read_bytes()).is_equal_to(C)
    assert_that(file_versions(pair)).contains(A, B)
    _assert_conflict(transaction, 0)


def test_copy_stays_when_its_source_changed(pair: Path) -> None:
    """The copy is the last place that holds the version the user overwrote."""

    def steps(txn: FileSystemTransaction) -> None:
        """Copy a file and then edit the file that was copied."""
        _apply(txn, "copy", pair)
        (pair / "a").write_bytes(C)

    transaction = abort_after(steps)

    assert_that((pair / "b").read_bytes()).is_equal_to(A)
    assert_that(file_versions(pair)).contains(A, B, C)
    _assert_conflict(transaction, 0)


def test_rewritten_companion_in_a_copied_folder_is_not_a_change(
    tmp_path: Path,
) -> None:
    """Undoing a later step may leave other attributes, but the same file."""
    magic = b"\x00\x05\x16\x07"
    folder = tmp_path / "C"
    folder.mkdir()
    (folder / "f").write_bytes(A)
    (folder / "._f").write_bytes(magic + b"original")
    before = describe_tree(tmp_path)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy the folder and let the system rewrite the companion."""
        txn.copy(folder, tmp_path / "B")
        (tmp_path / "B" / "._f").write_bytes(magic + b"replaced")

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("backup_place", ["default", "through-link"])
def test_log_names_no_backup_that_the_undo_removed(
    tmp_path: Path,
    backup_place: str,
) -> None:
    """A backup goes with the copied folder, or is named where it stays."""
    folder, target = tmp_path / "C", tmp_path / "B"
    folder.mkdir()
    (folder / "f").write_bytes(A)
    (tmp_path / "new").write_bytes(B)
    through_link = backup_place == "through-link"
    if through_link:
        (tmp_path / "link").symlink_to(folder)
    before = describe_tree(tmp_path)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy a folder or a link to one and overwrite a file through it."""
        txn.copy(tmp_path / "link" if through_link else folder, target)
        txn.move(tmp_path / "new", target / "f")
        assert_that(txn.logs[1].backups).is_length(1)

    transaction = abort_after(steps, backup=True)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    backups = transaction.logs[1].backups
    assert_that(backups).is_length(1 if through_link else 0)
    for path in backups:
        assert_that(path.parent).is_equal_to(folder / ".winnow-backups")
        assert_that(path.read_bytes()).is_equal_to(A)


@operations
@pytest.mark.parametrize("persistent", [False, True], ids=["once", "from-then-on"])
@pytest.mark.parametrize("contested", [False, True], ids=["clean", "conflict"])
@pytest.mark.parametrize("folder", [False, True], ids=["file", "folder"])
def test_failure_at_any_undo_step_keeps_every_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    persistent: bool,
    contested: bool,
    folder: bool,
) -> None:
    """Whichever call of the undo fails, all versions stay and are named."""
    for failing in range(50):
        root = tmp_path / str(failing)
        root.mkdir()
        _write_version(root / "a", A, folder=folder)
        _write_version(root / "b", B, folder=folder)
        failed: list[int] = []

        def fail(
            index: int,
            *,
            selected: int = failing,
            seen: list[int] = failed,
        ) -> None:
            """Fail the selected call, and the later ones when persistent."""
            if index == selected or (persistent and index > selected):
                seen.append(index)
                raise OSError(errno.EIO, "injected")

        with monkeypatch.context() as patches:

            def steps(
                txn: FileSystemTransaction,
                *,
                base: Path = root,
                active: pytest.MonkeyPatch = patches,
                action: Callable[[int], None] = fail,
            ) -> None:
                """Apply the operation, contest it, and start failing."""
                path = _apply(txn, operation, base)
                if contested:
                    _write_version(path, C, folder=folder)
                before_mutation(active, action)

            transaction = abort_after(steps, backup=False)

        expected = [A, B, *([C] if contested else [])]
        assert_that(file_versions(root)).contains(*expected)
        if transaction.rollback_errors:
            _assert_conflict(transaction, 0)
        if not failed:
            assert_that(bool(transaction.rollback_errors)).is_equal_to(contested)
            return
    pytest.fail("the undo never ran without a failure")


@operations
def test_late_arrival_at_any_undo_step_survives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """A file another program puts in place during the undo stays there."""
    for arrival in range(50):
        root = tmp_path / str(arrival)
        root.mkdir()
        (root / "a").write_bytes(A)
        (root / "b").write_bytes(B)
        path = root / ("b" if operation == "copy" else "a")
        reached: list[int] = []

        def arrive(
            index: int,
            *,
            selected: int = arrival,
            target: Path = path,
            seen: list[int] = reached,
        ) -> None:
            """Put a new file at the contested path."""
            if index == selected:
                seen.append(index)
                other = target.with_name("other")
                other.write_bytes(C)
                os.rename(other, target)

        with monkeypatch.context() as patches:

            def steps(
                txn: FileSystemTransaction,
                *,
                base: Path = root,
                active: pytest.MonkeyPatch = patches,
                action: Callable[[int], None] = arrive,
            ) -> None:
                """Apply the operation and start watching."""
                _apply(txn, operation, base)
                before_mutation(active, action)

            transaction = abort_after(steps, backup=False)

        if not reached:
            assert_that(transaction.rollback_errors).is_empty()
            assert_that(arrival).is_greater_than(0)
            return
        assert_that(file_versions(root)).contains(C)
        # Once the prior file is back, a program that replaces it has replaced
        # a restored file, which is its right.
        if transaction.rollback_errors:
            assert_that(file_versions(root)).contains(A, B)
            _assert_conflict(transaction, 0)
        assert_that(path.read_bytes()).is_equal_to(C)
    pytest.fail("the undo never ran without a late arrival")


@operations
def test_bytes_written_into_the_reserved_name_are_kept(
    pair: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Without hard links, a write right before the rename is saved aside."""
    contested = pair / ("b" if operation == "copy" else "a")

    def unsupported(*args: object, **kwargs: object) -> None:
        """Reject hard links as exFAT does."""
        raise OSError(errno.ENOTSUP, "not supported")

    working_replace = Path.replace

    def write_then_replace(self: Path, target: str | Path) -> Path:
        """Write to the target after its last check."""
        if Path(target) == contested:
            contested.write_bytes(C)
        return working_replace(self, target)

    def steps(txn: FileSystemTransaction) -> None:
        """Apply the operation and prepare the late write."""
        _apply(txn, operation, pair)
        monkeypatch.setattr(os, "link", unsupported)
        monkeypatch.setattr(Path, "replace", write_then_replace)

    transaction = abort_after(steps, backup=False)

    assert_that(file_versions(pair)).contains(A, B, C)
    _assert_conflict(transaction, 0)
    named = [path.read_bytes() for path in named_paths(transaction)]
    assert_that(named).contains(C)


def test_failed_step_that_restored_a_file_does_not_stop_the_undo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The staged stand-in of a copied file still counts as that file."""
    for name, content in (("in/a", A), ("in/b", B), ("in/c", C)):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(content)
    target = tmp_path / "lib" / "x"
    target.parent.mkdir()
    before = describe_tree(tmp_path)
    split_devices(monkeypatch)
    source = tmp_path / "in" / "b"
    split_replace = Path.replace

    def refuse_retiring(self: Path, target: str | Path) -> Path:
        """Refuse to set the moved source aside after the copy is in place."""
        if self == source and Path(target).parent == source.parent:
            raise OSError(errno.EIO, "injected")
        return split_replace(self, target)

    def steps(txn: FileSystemTransaction) -> None:
        """Copy, fail to move over the copy, and overwrite the copy."""
        txn.copy(tmp_path / "in" / "a", target)
        with monkeypatch.context() as patches:
            patches.setattr(Path, "replace", refuse_retiring)
            with pytest.raises(FileSystemOperationError):
                txn.move(source, target)
        assert_that(target.read_bytes()).is_equal_to(A)
        txn.copy(tmp_path / "in" / "c", target)

    transaction = abort_after(steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_failed_copy_over_a_folder_keeps_a_newer_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What takes the name of a folder set aside is not cleared away."""
    (tmp_path / "a").write_bytes(A)
    folder = tmp_path / "b"
    folder.mkdir()
    (folder / "x").write_bytes(B)
    working_replace = Path.replace

    def arrive(self: Path, target: str | Path) -> Path:
        """Let another program take the name, then fail to publish."""
        if Path(target) == folder and not folder.exists():
            folder.write_bytes(C)
            raise OSError(errno.EIO, "injected")
        return working_replace(self, target)

    monkeypatch.setattr(Path, "replace", arrive)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(FileSystemOperationError):
        with transaction as txn:
            txn.copy(tmp_path / "a", folder)

    assert_that(folder.read_bytes()).is_equal_to(C)
    assert_that(file_versions(tmp_path)).contains(A, B, C)
    assert_that(transaction.rollback_errors).is_length(1)


def test_recovery_name_already_taken_is_not_replaced(
    pair: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting the copy aside skips a private name that is in use."""
    names = iter(["taken", "free"])
    (pair / ".b.taken.rec").write_bytes(C)
    monkeypatch.setattr(
        recovery_module,
        "uuid4",
        lambda: SimpleNamespace(hex=next(names)),
    )

    transaction = abort_after(lambda txn: _apply(txn, "copy", pair))

    assert_that(transaction.rollback_errors).is_empty()
    assert_that((pair / ".b.taken.rec").read_bytes()).is_equal_to(C)
    assert_that((pair / "b").read_bytes()).is_equal_to(B)
