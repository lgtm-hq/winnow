"""Tests of what an aborted move names, ignores, leaves alone, and costs."""

from __future__ import annotations

import errno
import os
import sys
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    describe_tree,
    file_versions,
    simulate_companions,
    split_devices,
)
from winnow.fs import (
    FileSystemOperationError,
    FileSystemRecoveryError,
    FileSystemTransaction,
    OperationStatus,
    _exclusive_rename,
)
from winnow.fs import _recovery as recovery_module
from winnow.fs._ledger import RecoveryLedger
from winnow.fs._path_ops import remove_path

ORIGINAL = b"ONLY-ORIGINAL"
NEW_SOURCE = b"NEW-SOURCE"
LATE = b"LATE-ARRIVAL"
APPLE_DOUBLE = b"\x00\x05\x16\x07" + b"\x00" * 60

devices = pytest.mark.parametrize(
    "cross_device",
    [False, True],
    ids=["same-device", "exdev"],
)


def _abort(
    transaction: FileSystemTransaction,
    steps: Callable[[FileSystemTransaction], object],
) -> None:
    """Run steps in a transaction and abort it."""
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            steps(txn)
            raise RuntimeError("abort")


def _named_paths(transaction: FileSystemTransaction) -> list[Path]:
    """Return every path that the logs and the rollback errors name."""
    return [
        path
        for reporter in (*transaction.logs, *transaction.rollback_errors)
        for path in getattr(reporter, "retained_paths", ())
    ]


def _add_companions(folder: Path) -> None:
    """Write the companion files macOS keeps where attributes are unsupported.

    A staged file is skipped: the system renames its companion along with it.
    """
    for path in [entry for entry in folder.rglob("*") if entry.suffix != ".tmp"]:
        path.with_name(f"._{path.name}").write_bytes(APPLE_DOUBLE)


@pytest.fixture
def album(tmp_path: Path) -> tuple[Path, Path]:
    """Return a folder holding one nested original and where it moves to."""
    source, destination = tmp_path / "inbox" / "album", tmp_path / "library" / "album"
    (source / "raw").mkdir(parents=True)
    destination.parent.mkdir()
    (source / "p.jpg").write_bytes(ORIGINAL)
    (source / "raw" / "p.dng").write_bytes(ORIGINAL)
    return source, destination


@devices
@pytest.mark.parametrize("later", [False, True], ids=["alone", "with-backup"])
def test_system_companion_files_are_not_a_change(
    tmp_path: Path,
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    later: bool,
) -> None:
    """Companions that appear in a moved folder do not stop its return."""
    source, destination = album
    before = describe_tree(tmp_path)
    simulate_companions(monkeypatch)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the folder, back up a file in it, and add the companions."""
        txn.move(source, destination)
        if later:
            txn.delete(destination / "p.jpg")
        _add_companions(destination)

    transaction = FileSystemTransaction(backup=True)
    _abort(transaction, steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(destination.exists()).is_false()
    after = {
        name: content
        for name, content in describe_tree(tmp_path).items()
        if content != APPLE_DOUBLE
    }
    assert_that(after).is_equal_to(before)


@devices
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("._p.jpg", b"\x00\x05\x16\x08" + LATE),
        ("._p.jpg", b""),
        ("._missing.jpg", APPLE_DOUBLE),
        ("._", APPLE_DOUBLE),
        ("._.", APPLE_DOUBLE),
        ("p.jpg.copy", APPLE_DOUBLE),
        ("._p.jpg", None),
    ],
    ids=[
        "wrong-magic",
        "empty",
        "no-sibling",
        "no-name",
        "dot-name",
        "other-name",
        "directory",
    ],
)
def test_lookalike_companion_is_a_change(
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    name: str,
    content: bytes | None,
) -> None:
    """Anything that is not exactly a companion file keeps the folder."""
    source, destination = album
    simulate_companions(monkeypatch)
    if cross_device:
        split_devices(monkeypatch)
    extra = destination / name

    def steps(txn: FileSystemTransaction) -> None:
        """Move the folder and add the lookalike."""
        txn.move(source, destination)
        if content is None:
            extra.mkdir()
        else:
            extra.write_bytes(content)

    transaction = FileSystemTransaction(backup=False)
    _abort(transaction, steps)

    assert_that(extra.exists()).is_true()
    assert_that(transaction.logs[0].retained_paths).contains(destination)


@devices
def test_companion_the_original_also_has_is_compared(
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """A companion that was moved along counts like any other file."""
    source, destination = album
    (source / "._p.jpg").write_bytes(APPLE_DOUBLE)
    simulate_companions(monkeypatch)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the folder and extend its companion."""
        txn.move(source, destination)
        (destination / "._p.jpg").write_bytes(APPLE_DOUBLE + LATE)

    transaction = FileSystemTransaction(backup=False)
    _abort(transaction, steps)

    assert_that((destination / "._p.jpg").read_bytes()).ends_with(LATE)
    assert_that(transaction.logs[0].retained_paths).contains(destination)


def test_rewritten_companion_of_a_restored_file_is_not_a_change(
    tmp_path: Path,
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restoring a file makes the system write its companion again."""
    source, destination = album
    (source / "._p.jpg").write_bytes(APPLE_DOUBLE)
    before = describe_tree(tmp_path)
    simulate_companions(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the folder and give the companion a new modification time."""
        txn.move(source, destination)
        os.utime(destination / "._p.jpg", ns=(1, 1))

    transaction = FileSystemTransaction(backup=False)
    _abort(transaction, steps)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@devices
def test_moved_companion_file_itself_returns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """Moving a companion file next to its namesake can be undone."""
    source, destination = tmp_path / "inbox" / "._a", tmp_path / "library" / "._a"
    source.parent.mkdir()
    destination.parent.mkdir()
    source.write_bytes(APPLE_DOUBLE)
    destination.with_name("a").write_bytes(ORIGINAL)
    if cross_device:
        split_devices(monkeypatch)

    transaction = FileSystemTransaction(backup=False)
    _abort(transaction, lambda txn: txn.move(source, destination))

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(source.read_bytes()).is_equal_to(APPLE_DOUBLE)


def test_companions_made_while_returning_a_backup_are_not_a_change(
    tmp_path: Path,
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backup returned to such a volume brings companions of its own."""
    source, destination = album
    before = describe_tree(tmp_path)
    simulate_companions(monkeypatch)
    split_devices(monkeypatch)
    publish = recovery_module._publish_exclusive

    def publish_with_companion(
        *,
        staged: Path,
        target: Path,
        **options: Any,
    ) -> None:
        """Publish an entry, then add companions as the system would."""
        publish(staged=staged, target=target, **options)
        if target.suffix == ".bak":
            for path in (target, target.parent):
                path.with_name(f"._{path.name}").write_bytes(APPLE_DOUBLE)

    monkeypatch.setattr(recovery_module, "_publish_exclusive", publish_with_companion)

    def steps(txn: FileSystemTransaction) -> None:
        """Move the folder and back up a file in it."""
        txn.move(source, destination)
        txn.delete(destination / "p.jpg")

    transaction = FileSystemTransaction(backup=True)
    _abort(transaction, steps)

    assert_that(transaction.rollback_errors).is_empty()
    after = describe_tree(tmp_path)
    assert_that(after.pop("inbox/album/._.winnow-backups")).is_equal_to(APPLE_DOUBLE)
    assert_that(after).is_equal_to(before)


@devices
@pytest.mark.parametrize("linked_by", ["copy", "move"])
@pytest.mark.parametrize("occupied", [False, True], ids=["absent", "existing"])
def test_original_kept_behind_a_removed_link_is_named_where_it_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    linked_by: str,
    occupied: bool,
) -> None:
    """A path through a link that the rollback takes away is not reported."""
    folder, link, alias = tmp_path / "folder", tmp_path / "link", tmp_path / "alias"
    source = tmp_path / "a.jpg"
    folder.mkdir()
    link.symlink_to(folder)
    source.write_bytes(ORIGINAL)
    if occupied:
        (folder / "a.jpg").write_bytes(LATE)
    if cross_device:
        split_devices(monkeypatch)

    def steps(txn: FileSystemTransaction) -> None:
        """Move a file through a link this transaction made."""
        getattr(txn, linked_by)(link, alias)
        txn.move(source, alias / "a.jpg")
        source.write_bytes(NEW_SOURCE)

    transaction = FileSystemTransaction(backup=False)
    _abort(transaction, steps)

    named = _named_paths(transaction)
    assert_that(os.path.lexists(alias)).is_false()
    for path in named:
        assert_that(os.path.lexists(path)).described_as(str(path)).is_true()
    assert_that([path.read_bytes() for path in named]).contains(ORIGINAL, NEW_SOURCE)


@pytest.mark.parametrize("restorable", [True, False], ids=["vacant", "taken"])
def test_write_to_the_source_during_the_undo_keeps_the_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    restorable: bool,
) -> None:
    """The copy is only dropped while nobody can write to the original."""
    source, destination = tmp_path / "inbox" / "a", tmp_path / "library" / "a"
    source.parent.mkdir()
    destination.parent.mkdir()
    source.write_bytes(ORIGINAL)
    split_devices(monkeypatch)
    drop = remove_path
    versions: list[list[bytes]] = []

    def write_then_drop(path: Path) -> None:
        """Write to the source path the way another program would."""
        if source.exists() or not restorable:
            source.write_bytes(NEW_SOURCE)
        drop(path)
        versions.append(file_versions(tmp_path))

    monkeypatch.setattr(recovery_module, "remove_path", write_then_drop)

    transaction = FileSystemTransaction(backup=False)
    _abort(transaction, lambda txn: txn.move(source, destination))

    assert_that(versions).is_length(1)
    assert_that(versions[0]).contains(ORIGINAL)
    assert_that(file_versions(tmp_path)).contains(ORIGINAL)
    if restorable:
        assert_that(source.read_bytes()).is_equal_to(ORIGINAL)
        assert_that(transaction.rollback_errors).is_empty()
    else:
        assert_that(source.read_bytes()).is_equal_to(NEW_SOURCE)
        named = [path.read_bytes() for path in _named_paths(transaction)]
        assert_that(named).contains(ORIGINAL, NEW_SOURCE)


@pytest.mark.parametrize("failing", ["copy", "publish"])
def test_copy_that_still_holds_a_backup_is_named_and_kept(
    tmp_path: Path,
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    """A full disk while saving a backup keeps the moved copy it lies in."""
    source, _ = album
    template, library = tmp_path / "template", tmp_path / "shelf"
    template.mkdir()
    split_devices(monkeypatch)
    working_link, working_replace = os.link, Path.replace

    def refuse(path: str | Path) -> None:
        """Refuse to store anything under a backup's name."""
        parts = Path(path).name.split(".bak")
        if parts[1:] == ([""] if failing == "publish" else parts[1:]) and parts[1:]:
            raise OSError(errno.ENOSPC, "injected")

    def link(src: Path, dst: Path, *, follow_symlinks: bool = True) -> None:
        """Hard link unless the disk is full."""
        refuse(dst)
        working_link(src, dst, follow_symlinks=follow_symlinks)

    def replace(self: Path, target: str | Path) -> Path:
        """Rename unless the disk is full."""
        refuse(target)
        return working_replace(self, target)

    def steps(txn: FileSystemTransaction) -> None:
        """Back up a file inside a moved copy inside a copied folder."""
        txn.copy(template, library)
        txn.move(source, library / "album")
        txn.delete(library / "album" / "p.jpg")
        monkeypatch.setattr(os, "link", link)
        monkeypatch.setattr(Path, "replace", replace)
        if failing == "copy":
            monkeypatch.setattr(
                "winnow.fs.transaction.copy_path",
                lambda *, source, destination, **_: refuse(destination),
            )

    transaction = FileSystemTransaction(backup=True)
    _abort(transaction, steps)

    copied, moved, deleted = transaction.logs
    (backup,) = deleted.backups
    held = backup.parent.parent
    assert_that(backup.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(held.parent).is_equal_to(library)
    assert_that(moved.retained_paths).contains(held)
    assert_that(copied.status).is_equal_to(OperationStatus.APPLIED)
    assert_that((source / "p.jpg").read_bytes()).is_equal_to(ORIGINAL)
    assert_that(list(source.rglob("*.tmp"))).is_empty()
    for path in _named_paths(transaction):
        assert_that(os.path.lexists(path)).described_as(str(path)).is_true()


def _undo_calls(root: Path, *, operation: str, kind: str, steps: int) -> int:
    """Return how many function calls the undo of a number of steps makes."""
    pairs = [
        (root / "in" / str(index), root / "lib" / str(index)) for index in range(steps)
    ]
    for source, destination in pairs:
        for path in (source, destination):
            path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "folders":
            made = destination if operation == "delete" else source
            made.mkdir()
            (made / "p").write_bytes(ORIGINAL)
        else:
            source.write_bytes(ORIGINAL)
            destination.write_bytes(LATE)
    calls = 0

    def count_call(_frame: FrameType, event: str, _argument: object) -> None:
        """Count calls of Python and built-in functions."""
        nonlocal calls
        calls += event in ("call", "c_call")

    transaction = FileSystemTransaction(backup=True)
    with transaction as txn:
        for source, destination in pairs:
            if operation == "delete":
                txn.delete(destination)
            else:
                getattr(txn, operation)(source, destination)
            if kind == "folders" and operation != "delete":
                txn.delete(destination / "p")
            if kind == "conflicts":
                contested = source if operation == "move" else destination
                contested.write_bytes(NEW_SOURCE)
        previous = sys.getprofile()
        sys.setprofile(count_call)
        try:
            errors = txn.rollback()
        finally:
            sys.setprofile(previous)
    assert_that(errors).is_length(steps if kind == "conflicts" else 0)
    return calls


@pytest.mark.parametrize("operation", ["move", "copy", "delete"])
@pytest.mark.parametrize("kind", ["files", "folders", "conflicts"])
def test_undo_work_grows_in_line_with_the_steps(
    tmp_path: Path,
    operation: str,
    kind: str,
) -> None:
    """Four times the steps take about four times the calls, not sixteen."""
    few = _undo_calls(tmp_path / "few", operation=operation, kind=kind, steps=10)
    many = _undo_calls(tmp_path / "many", operation=operation, kind=kind, steps=40)

    assert_that(many / few).is_less_than(4.5)


def test_unreadable_path_stays_in_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a path known to be gone is dropped from an earlier error."""
    unknown, gone = tmp_path / "locked" / "a", tmp_path / "gone"
    error = FileSystemRecoveryError("kept", retained_paths=[unknown, gone])
    working_lstat = os.lstat

    def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        """Refuse to look into the locked folder."""
        if Path(path) == unknown:
            raise PermissionError(errno.EACCES, "injected")
        return working_lstat(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(Path, "lstat", lambda self: lstat(self))

    error.drop_vanished_paths()

    assert_that(error.retained_paths).is_equal_to((unknown,))
    assert_that(error.context.details["retained_paths"]).is_equal_to([str(unknown)])


def test_discard_duplicate_refuses_what_it_cannot_inspect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two missing snapshots are equal, but they prove nothing."""
    copy, original = tmp_path / "copy", tmp_path / "original"
    copy.write_bytes(ORIGINAL)
    original.write_bytes(ORIGINAL)
    monkeypatch.setattr(recovery_module, "take_snapshot", lambda *_, **__: None)
    report = recovery_module.RecoveryReport()

    deleted = recovery_module.discard_duplicate(copy, of=original, report=report)

    assert_that(deleted).is_false()
    assert_that(copy.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(report.retained).is_equal_to([copy, original])


@devices
@pytest.mark.parametrize("failing", ["backup", "publish"])
@pytest.mark.parametrize("later", ["copy", "move", "delete"])
def test_failed_step_keeps_a_backup_folder_that_was_already_there(
    tmp_path: Path,
    album: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    failing: str,
    later: str,
) -> None:
    """Only a backup folder the failed step made itself is removed again."""
    source, destination = album
    (source / ".winnow-backups").mkdir()
    replacement = destination.parent / "new.jpg"
    replacement.write_bytes(NEW_SOURCE)
    if cross_device:
        split_devices(monkeypatch)
    working_replace = Path.replace
    failed: list[Path] = []

    def fail_once(self: Path, target: str | Path) -> Path:
        """Fail the first rename that stores the backup or uses the file."""
        storing = Path(target).suffix == ".bak"
        using = destination / "p.jpg" in (self, Path(target))
        if not failed and (storing if failing == "backup" else using):
            failed.append(self)
            raise OSError(errno.ENOSPC, "injected")
        return working_replace(self, target)

    transaction = FileSystemTransaction(backup=True)
    with pytest.raises(FileSystemOperationError):
        with transaction as txn:
            txn.move(source, destination)
            monkeypatch.setattr(Path, "replace", fail_once)
            if failing == "publish":
                seam = "rename_exclusive" if later == "delete" else "exchange"
                monkeypatch.setattr(_exclusive_rename, seam, fail_once)
            if later == "delete":
                txn.delete(destination / "p.jpg")
            else:
                getattr(txn, later)(replacement, destination / "p.jpg")

    assert_that(transaction.rollback_errors).is_empty()
    assert_that((source / "p.jpg").read_bytes()).is_equal_to(ORIGINAL)
    assert_that(list((source / ".winnow-backups").iterdir())).is_empty()


def test_aborted_folder_move_finds_a_backup_listed_in_another_unicode_form(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An accented backup name is recognized however the volume spells it."""
    name = unicodedata.normalize("NFC", "r\u00e9sum\u00e9.jpg")
    source, destination = tmp_path / "album", tmp_path / "library"
    source.mkdir()
    (source / name).write_bytes(ORIGINAL)
    list_folder = os.walk

    def list_decomposed(top: Path) -> Iterator[tuple[str, list[str], list[str]]]:
        for folder, folders, files in list_folder(top):
            for file in files:
                other = Path(folder, unicodedata.normalize("NFD", file))
                if not other.exists():
                    os.link(Path(folder, file), other)
            yield (
                folder,
                folders,
                [unicodedata.normalize("NFD", file) for file in files],
            )

    monkeypatch.setattr("winnow.fs._ledger.os.walk", list_decomposed)
    ledger = RecoveryLedger()
    with FileSystemTransaction(backup=True) as transaction:
        transaction.move(source, destination)
        log = transaction.delete(destination / name)
        ledger.logs.extend(transaction.logs)
        (backup,) = log.backups
        ledger.record_backup(backup)

        (found,) = ledger.backups_in(destination)

    assert_that(found.name).is_not_equal_to(backup.name)
    assert_that(found.samefile(backup)).is_true()
