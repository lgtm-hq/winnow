"""A commit removes what its steps set aside, wherever that is by then."""

from __future__ import annotations

import os
from collections.abc import Callable
from itertools import count
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    abort_after,
    describe_tree,
    file_versions,
    set_aside_files,
    simulate_companions,
    split_devices,
)
from winnow.fs import (
    FileSystemOperationError,
    FileSystemRecoveryError,
    FileSystemTransaction,
)

DELETED = b"deleted"
FOREIGN = b"another program's"
Steps = Callable[[FileSystemTransaction, Path], object]


def _move(txn: FileSystemTransaction, root: Path) -> None:
    """Move the album."""
    txn.move(root / "album", root / "library" / "album")


def _move_twice(txn: FileSystemTransaction, root: Path) -> None:
    """Move the album, and then the folder it is in."""
    _move(txn, root)
    txn.move(root / "library", root / "shelf" / "library")


def _move_back(txn: FileSystemTransaction, root: Path) -> None:
    """Move the album away and return it."""
    _move(txn, root)
    txn.move(root / "library" / "album", root / "album")


def _copy(txn: FileSystemTransaction, root: Path) -> None:
    """Copy the album, and then move the original."""
    txn.copy(root / "album", root / "library" / "copy")
    _move(txn, root)


def _delete(txn: FileSystemTransaction, root: Path) -> None:
    """Delete the album, and then move the folder it was in."""
    _move(txn, root)
    txn.delete(root / "library" / "album")
    txn.move(root / "library", root / "shelf" / "library")


def _replace(txn: FileSystemTransaction, root: Path) -> None:
    """Move another folder over the album."""
    txn.move(root / "other", root / "album")


later_steps = pytest.mark.parametrize(
    "later",
    [_move, _move_twice, _move_back, _copy, _delete, _replace],
)
devices = pytest.mark.parametrize("cross_device", [False, True])
backups = pytest.mark.parametrize("backup", [False, True])


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Return a folder with an album, and places to move it to."""
    for name in ("album/sub", "library", "shelf", "other"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("x", "é", "sub/x"):
        (tmp_path / "album" / name).write_bytes(DELETED)
    (tmp_path / "album" / "y").write_bytes(b"replaced")
    (tmp_path / "album" / "z").write_bytes(b"kept")
    (tmp_path / "new").write_bytes(b"new")
    return tmp_path


def _set_entries_aside(txn: FileSystemTransaction, root: Path) -> None:
    """Delete files and a folder in the album, and overwrite a file."""
    txn.delete(root / "album" / "x")
    txn.delete(root / "album" / "é")
    txn.delete(root / "album" / "sub" / "x")
    txn.delete(root / "album" / "sub")
    txn.copy(root / "new", root / "album" / "y")


def _set_one_aside(txn: FileSystemTransaction, root: Path) -> Path:
    """Delete one file in the album and return the path it was set aside at."""
    txn.delete(root / "album" / "x")
    (path,) = set_aside_files(root)
    return path


def test_commit_leaves_no_hidden_file_in_a_moved_folder(tmp_path: Path) -> None:
    """A file deleted from a folder that moves afterwards is really gone."""
    album, moved = tmp_path / "album", tmp_path / "library" / "album"
    album.mkdir()
    moved.parent.mkdir()
    (album / "x").write_bytes(DELETED)
    (album / "y").write_bytes(b"kept")

    with FileSystemTransaction(backup=False) as transaction:
        transaction.delete(album / "x")
        transaction.move(album, moved)

    assert_that(set_aside_files(tmp_path)).is_empty()
    assert_that([path.name for path in moved.iterdir()]).is_equal_to(["y"])


@later_steps
@devices
@backups
def test_commit_removes_what_was_set_aside_in_a_folder_used_later(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    later: Steps,
    cross_device: bool,
    backup: bool,
) -> None:
    """Neither the folder, nor a copy or a backup of it, keeps a hidden file."""
    if cross_device:
        split_devices(monkeypatch)

    with FileSystemTransaction(backup=backup) as transaction:
        _set_entries_aside(transaction, root)
        later(transaction, root)

    assert_that(set_aside_files(root)).is_empty()
    if not backup:
        assert_that(file_versions(root)).does_not_contain(DELETED, b"replaced")


@later_steps
@devices
@backups
def test_abort_restores_what_was_set_aside_in_a_folder_used_later(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    later: Steps,
    cross_device: bool,
    backup: bool,
) -> None:
    """An abort of the same steps puts everything back and reports nothing."""
    before = describe_tree(root)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Set entries aside, then use their folder."""
        _set_entries_aside(txn, root)
        later(txn, root)

    transaction = abort_after(steps, backup=backup)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(root)).is_equal_to(before)
    assert_that(set_aside_files(root)).is_empty()


@pytest.mark.parametrize("restored", [True, False])
def test_failed_step_does_not_lose_track_of_a_hidden_file(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    restored: bool,
) -> None:
    """It is found after a failed move, also if the folder could not be put back."""
    (root / "library" / "album").mkdir()
    working_replace = Path.replace
    failed_publish = False

    def replace(self: Path, target: str | Path) -> Path:
        """Rename the folder into staging, but not on from there."""
        nonlocal failed_publish
        target = Path(target)
        if target.name == "album":
            if target.parent != root and not failed_publish:
                failed_publish = True
                raise OSError("injected")
            if target.parent == root and not restored:
                raise OSError("injected")
        return working_replace(self, target)

    with FileSystemTransaction(backup=False) as transaction:
        _set_one_aside(transaction, root)
        with monkeypatch.context() as patches:
            patches.setattr(Path, "replace", replace)
            with pytest.raises(FileSystemOperationError) as caught:
                _move(transaction, root)

    assert_that(isinstance(caught.value, FileSystemRecoveryError)).is_not_equal_to(
        restored,
    )
    assert_that((root / "album").exists()).is_equal_to(restored)
    assert_that(file_versions(root)).is_length(5)
    assert_that([path for path in set_aside_files(root) if path.is_file()]).is_empty()


def test_commit_names_each_hidden_file_it_cannot_remove(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error gives the present path of each file, and all are attempted."""
    split_devices(monkeypatch)
    attempts: list[Path] = []

    def refuse(path: Path) -> None:
        """Fail as a folder without write permission does."""
        attempts.append(path)
        raise PermissionError("injected")

    monkeypatch.setattr("winnow.fs._cleanup.remove_path", refuse)
    transaction = FileSystemTransaction(backup=False)
    transaction.__enter__()
    transaction.delete(root / "album" / "x")
    transaction.move(root / "new", root / "album" / "y")
    _move(transaction, root)

    with pytest.raises(FileSystemOperationError) as caught:
        transaction.commit()

    left = set_aside_files(root)
    named = str(caught.value.context.details["errors"])
    assert_that(attempts).is_length(4).contains(*left)
    for path in left:
        assert_that(named).contains(str(path))


def test_file_with_a_similar_name_is_kept(root: Path) -> None:
    """Only the very entry that a step set aside is removed or left out."""
    moved, copy = root / "library" / "album", root / "library" / "copy"
    with FileSystemTransaction(backup=False) as transaction:
        hidden = _set_one_aside(transaction, root)
        similar = f".x.{'0' * 32}.tmp"
        (root / "album" / similar).write_bytes(FOREIGN)
        # The same name in another folder, and even the same file.
        (root / "album" / "sub" / hidden.name).write_bytes(FOREIGN)
        os.link(hidden, root / "other" / hidden.name)
        _copy(transaction, root)
        transaction.copy(root / "other", root / "library" / "other")

    for folder in (moved, copy):
        assert_that((folder / similar).read_bytes()).is_equal_to(FOREIGN)
        assert_that((folder / "sub" / hidden.name).read_bytes()).is_equal_to(FOREIGN)
        assert_that((folder / hidden.name).exists()).is_false()
    for name in ("other", "library/other"):
        assert_that((root / name / hidden.name).read_bytes()).is_equal_to(DELETED)


@pytest.mark.parametrize("moves", [False, True])
def test_file_that_took_the_place_of_a_hidden_file_is_kept(
    root: Path,
    moves: bool,
) -> None:
    """The commit leaves a file it does not know, and names it."""
    transaction = FileSystemTransaction(backup=False)
    transaction.__enter__()
    hidden = _set_one_aside(transaction, root)
    (root / "foreign").write_bytes(FOREIGN)
    (root / "foreign").replace(hidden)
    if moves:
        _move(transaction, root)
        hidden = root / "library" / "album" / hidden.name

    with pytest.raises(FileSystemOperationError) as caught:
        transaction.commit()

    assert_that(hidden.read_bytes()).is_equal_to(FOREIGN)
    assert_that(str(caught.value.context.details["errors"])).contains(str(hidden))


def test_link_to_an_unreadable_place_can_replace_another(tmp_path: Path) -> None:
    """Where a moved link leads does not matter, not even when it cannot be read."""
    source, destination, closed = tmp_path / "a", tmp_path / "b", tmp_path / "b" / "f"
    source.mkdir()
    closed.mkdir(parents=True)
    (source / "link").symlink_to("f/x")
    (destination / "link").symlink_to("elsewhere")
    closed.chmod(0)

    try:
        with FileSystemTransaction() as txn:
            txn.move(source / "link", destination / "link")
    finally:
        closed.chmod(0o700)

    assert_that(set_aside_files(tmp_path)).is_empty()
    assert_that(os.readlink(destination / "link")).is_equal_to("f/x")


def test_commit_says_when_another_program_moved_the_folder(root: Path) -> None:
    """A hidden file that is out of reach is named, not passed over."""
    transaction = FileSystemTransaction(backup=False)
    transaction.__enter__()
    hidden = _set_one_aside(transaction, root)
    (root / "album").rename(root / "elsewhere")
    (root / "album").mkdir()

    with pytest.raises(FileSystemOperationError) as caught:
        transaction.commit()

    assert_that(str(caught.value.context.details["errors"])).contains(str(hidden))
    assert_that((root / "elsewhere" / hidden.name).exists()).is_true()


def test_copy_leaves_out_the_companion_of_a_hidden_file(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What macOS keeps beside a hidden file on exFAT is not copied either."""
    copy = root / "library" / "copy"
    magic = b"\x00\x05\x16\x07"
    simulate_companions(monkeypatch)
    with FileSystemTransaction(backup=False) as transaction:
        hidden = _set_one_aside(transaction, root)
        hidden.with_name(f"._{hidden.name}").write_bytes(magic)
        (root / "album" / "._z").write_bytes(magic)
        transaction.copy(root / "album", copy)

    names = [path.name for path in copy.iterdir()]
    assert_that(names).contains("._z").does_not_contain(f"._{hidden.name}")


def test_commit_work_grows_with_the_number_of_steps_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Twice the steps take twice the inspections, and no folder is listed."""

    def inspections(steps: int) -> int:
        """Delete files in folders that move, and count what the commit looks at."""
        root = tmp_path / str(steps)
        calls = count()
        transaction = FileSystemTransaction(backup=False)
        transaction.__enter__()
        for index in range(steps):
            folder = root / f"in-{index}"
            folder.mkdir(parents=True)
            (folder / "x").write_bytes(DELETED)
            transaction.delete(folder / "x")
            transaction.move(folder, root / f"out-{index}")
        lstat = Path.lstat

        def counted(self: Path) -> os.stat_result:
            """Count one inspection."""
            next(calls)
            return lstat(self)

        with monkeypatch.context() as patches:
            patches.setattr(Path, "lstat", counted)
            for name in ("listdir", "scandir", "walk"):
                patches.delattr(os, name)
            transaction.commit()
        assert_that(set_aside_files(root)).is_empty()
        return next(calls)

    assert_that(inspections(40)).is_equal_to(2 * inspections(20)).is_greater_than(0)
