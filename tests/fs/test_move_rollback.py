"""Byte-level tests that a move rollback never loses a version of any file."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    before_mutation,
    describe_tree,
    file_versions,
    split_devices,
)
from winnow.fs import (
    FileSystemOperationError,
    FileSystemRecoveryError,
    FileSystemRollbackError,
    FileSystemTransaction,
    OperationLog,
    OperationStatus,
    _exclusive_rename,
    atomic_move,
)
from winnow.fs import _recovery as recovery_module
from winnow.fs import transaction as transaction_module
from winnow.fs._compare import same_content

ORIGINAL = b"ONLY-ORIGINAL"
OLD_DESTINATION = b"OLD-DESTINATION"
NEW_SOURCE = b"NEW-SOURCE"
LATE = b"LATE-ARRIVAL"

backup_modes = pytest.mark.parametrize(
    "backup",
    [False, True],
    ids=["unbacked", "backed"],
)
devices = pytest.mark.parametrize(
    "cross_device",
    [False, True],
    ids=["same-device", "exdev"],
)


def _retained_versions(transaction: FileSystemTransaction) -> list[bytes]:
    """Return the bytes stored at every path the rollback errors name."""
    return [
        version
        for error in transaction.rollback_errors
        if isinstance(error, FileSystemRecoveryError)
        for path in error.retained_paths
        for version in ([path.read_bytes()] if path.is_file() else file_versions(path))
    ]


def _roll_back_move(
    source: Path,
    destination: Path,
    *,
    backup: bool = False,
    interfere: Callable[[], object] = lambda: None,
) -> tuple[FileSystemTransaction, OperationLog]:
    """Move a path, run interfering code, and abort the transaction."""
    transaction = FileSystemTransaction(backup=backup)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            log = txn.move(source, destination)
            interfere()
            raise RuntimeError("abort")
    return transaction, log


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    """Return a source holding the only original and a vacant destination."""
    source = tmp_path / "inbox" / "a.jpg"
    destination = tmp_path / "library" / "b.jpg"
    source.parent.mkdir()
    destination.parent.mkdir()
    source.write_bytes(ORIGINAL)
    return source, destination


@backup_modes
@devices
@pytest.mark.parametrize(
    "occupied",
    [False, True],
    ids=["destination-absent", "destination-existing"],
)
def test_recreated_source_keeps_every_version(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    cross_device: bool,
    occupied: bool,
) -> None:
    """Rolling back onto a recreated source keeps all bytes and reports them."""
    source, destination = pair
    expected = [ORIGINAL, NEW_SOURCE]
    if occupied:
        destination.write_bytes(OLD_DESTINATION)
        expected.append(OLD_DESTINATION)
    if cross_device:
        split_devices(monkeypatch)

    transaction, log = _roll_back_move(
        source,
        destination,
        backup=backup,
        interfere=lambda: source.write_bytes(NEW_SOURCE),
    )

    assert_that(file_versions(tmp_path)).contains(*expected)
    assert_that(source.read_bytes()).is_equal_to(NEW_SOURCE)
    if occupied:
        assert_that(destination.read_bytes()).is_equal_to(OLD_DESTINATION)
    assert_that(_retained_versions(transaction)).contains(ORIGINAL, NEW_SOURCE)
    assert_that(log.status).is_equal_to(OperationStatus.APPLIED)
    assert_that(log.retained_paths).is_not_empty()
    assert_that(log.as_dict()["retained_paths"]).is_equal_to(
        [str(path) for path in log.retained_paths],
    )


@backup_modes
@devices
@pytest.mark.parametrize("kind", ["file", "directory", "symlink"])
def test_clean_rollback_restores_the_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    cross_device: bool,
    kind: str,
) -> None:
    """An undisturbed rollback restores every entry and lists its backup."""
    source, destination = tmp_path / "inbox" / "a", tmp_path / "library" / "b"
    for path, payload in ((source, ORIGINAL), (destination, OLD_DESTINATION)):
        path.parent.mkdir()
        if kind == "file":
            path.write_bytes(payload)
        elif kind == "directory":
            (path / "nested").mkdir(parents=True)
            (path / "nested" / "leaf").write_bytes(payload)
        else:
            path.symlink_to(payload.decode())
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)

    transaction, log = _roll_back_move(source, destination, backup=backup)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(log.status).is_equal_to(OperationStatus.ROLLED_BACK)
    assert_that(log.as_dict()).does_not_contain_key("retained_paths")
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(log.backups).is_length(1 if backup else 0)
    for path in log.backups:
        assert_that(os.path.lexists(path)).is_true()


@devices
@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_recreated_source_keeps_other_entry_kinds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    kind: str,
) -> None:
    """Directories and symlinks survive a recreated source as files do."""
    source, destination = tmp_path / "inbox" / "a", tmp_path / "library" / "b"
    source.parent.mkdir()
    destination.mkdir(parents=True)
    (destination / "old").write_bytes(OLD_DESTINATION)
    if kind == "directory":
        source.mkdir()
        (source / "leaf").write_bytes(ORIGINAL)
    else:
        source.symlink_to("original-target")
    if cross_device:
        split_devices(monkeypatch)

    def recreate() -> None:
        """Occupy the source with an empty directory."""
        source.mkdir()

    transaction, _ = _roll_back_move(source, destination, interfere=recreate)

    tree = describe_tree(tmp_path)
    kept = ORIGINAL if kind == "directory" else "-> original-target"
    assert_that(list(tree.values())).contains(kept, OLD_DESTINATION)
    assert_that(list(source.iterdir())).is_empty()
    assert_that((destination / "old").read_bytes()).is_equal_to(OLD_DESTINATION)
    assert_that(transaction.rollback_errors).is_length(1)


@backup_modes
@devices
@pytest.mark.parametrize("change", ["edit", "swap", "remove"])
def test_changed_destination_is_never_cleared(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    cross_device: bool,
    change: str,
) -> None:
    """A destination that changed after the move stays, next to staged data."""
    source, destination = pair
    destination.write_bytes(OLD_DESTINATION)
    elsewhere = tmp_path / "elsewhere"
    if cross_device:
        split_devices(monkeypatch)

    def interfere() -> None:
        """Change the destination the way another program would."""
        if change != "edit":
            os.rename(destination, elsewhere)
        if change != "remove":
            destination.write_bytes(LATE)

    transaction, log = _roll_back_move(
        source,
        destination,
        backup=backup,
        interfere=interfere,
    )

    versions = file_versions(tmp_path)
    assert_that(versions).contains(OLD_DESTINATION)
    if change == "remove":
        assert_that(destination.read_bytes()).is_equal_to(OLD_DESTINATION)
    else:
        assert_that(destination.read_bytes()).is_equal_to(LATE)
        assert_that(_retained_versions(transaction)).contains(LATE, OLD_DESTINATION)
        assert_that(log.status).is_equal_to(OperationStatus.APPLIED)
    if change != "edit" or cross_device:
        assert_that(versions).contains(ORIGINAL)
    if cross_device:
        assert_that(source.read_bytes()).is_equal_to(ORIGINAL)
    else:
        assert_that(transaction.rollback_errors).is_not_empty()


@backup_modes
@devices
@pytest.mark.parametrize("recreated", [False, True], ids=["clean", "conflict"])
@pytest.mark.parametrize("persistent", [False, True], ids=["once", "from-then-on"])
def test_failure_at_any_recovery_step_keeps_every_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    cross_device: bool,
    recreated: bool,
    persistent: bool,
) -> None:
    """No failing filesystem call during a rollback costs a version."""
    for failing_index in range(50):
        root = tmp_path / str(failing_index)
        source, destination = root / "inbox" / "a", root / "library" / "b"
        source.parent.mkdir(parents=True)
        destination.parent.mkdir()
        source.write_bytes(ORIGINAL)
        destination.write_bytes(OLD_DESTINATION)
        before = describe_tree(root)
        reached: list[int] = []

        with monkeypatch.context() as patches:
            if cross_device:
                split_devices(patches)

            def fail(
                index: int,
                *,
                first: int = failing_index,
                seen: list[int] = reached,
            ) -> None:
                """Fail the selected call, and later ones when persistent."""
                if index == first or (persistent and index > first):
                    seen.append(index)
                    raise OSError(errno.EIO, "injected")

            def interfere(
                *,
                path: Path = source,
                active: pytest.MonkeyPatch = patches,
                action: Callable[[int], object] = fail,
            ) -> None:
                """Recreate the source, then start failing."""
                if recreated:
                    path.write_bytes(NEW_SOURCE)
                before_mutation(active, action)

            transaction, log = _roll_back_move(
                source,
                destination,
                backup=backup,
                interfere=interfere,
            )

        assert_that(file_versions(root)).contains(ORIGINAL, OLD_DESTINATION)
        if recreated:
            assert_that(source.read_bytes()).is_equal_to(NEW_SOURCE)
        if log.status is OperationStatus.ROLLED_BACK:
            assert_that(describe_tree(root)).is_equal_to(before)
        else:
            assert_that(transaction.rollback_errors).is_not_empty()
        if not reached:
            assert_that(failing_index).is_greater_than(1)
            return
    pytest.fail("the rollback never ran without an injected failure")


@backup_modes
@devices
@pytest.mark.parametrize("persistent", [False, True], ids=["once", "from-then-on"])
@pytest.mark.parametrize("recreated", [False, True], ids=["undisturbed", "recreated"])
def test_failure_at_any_move_step_keeps_every_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
    cross_device: bool,
    persistent: bool,
    recreated: bool,
) -> None:
    """A move that fails anywhere restores the tree or names what it kept."""
    for failing_index in range(50):
        root = tmp_path / str(failing_index)
        source, destination = root / "inbox" / "a", root / "library" / "b"
        source.parent.mkdir(parents=True)
        destination.parent.mkdir()
        source.write_bytes(ORIGINAL)
        destination.write_bytes(OLD_DESTINATION)
        before = describe_tree(root)
        extra: list[bytes] = []

        def fail(
            index: int,
            *,
            first: int = failing_index,
            path: Path = source,
            arrived: list[bytes] = extra,
        ) -> None:
            """Fail the selected call, recreating a vacated source first."""
            if index == first and recreated and not path.exists():
                path.write_bytes(NEW_SOURCE)
                arrived.append(NEW_SOURCE)
            if index == first or (persistent and index > first):
                raise OSError(errno.EIO, "injected")

        failure: FileSystemOperationError | None = None
        with monkeypatch.context() as patches:
            if cross_device:
                split_devices(patches)
            before_mutation(patches, fail)
            try:
                with FileSystemTransaction(backup=backup) as transaction:
                    transaction.move(source, destination)
                    # Every step of the move itself has had its turn.
                    raise StopIteration
            except StopIteration:
                assert_that(failing_index).is_greater_than(2)
                return
            except FileSystemOperationError as error:
                failure = error

        assert_that(file_versions(root)).contains(ORIGINAL, OLD_DESTINATION, *extra)
        if isinstance(failure, FileSystemRecoveryError):
            assert_that(failure.retained_paths).is_not_empty()
            assert_that(transaction.rollback_errors).contains(failure)
        else:
            assert_that(describe_tree(root)).is_equal_to(before)
    pytest.fail("the move never ran without an injected failure")


@devices
@pytest.mark.parametrize("contested", ["source", "destination"])
def test_late_arrival_at_any_recovery_step_survives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    contested: str,
) -> None:
    """An entry another program swaps in mid-rollback is never overwritten."""
    for arrival_index in range(50):
        root = tmp_path / str(arrival_index)
        source, destination = root / "inbox" / "a", root / "library" / "b"
        source.parent.mkdir(parents=True)
        destination.parent.mkdir()
        source.write_bytes(ORIGINAL)
        destination.write_bytes(OLD_DESTINATION)
        path = source if contested == "source" else destination
        reached: list[int] = []

        with monkeypatch.context() as patches:
            if cross_device:
                split_devices(patches)

            def arrive(
                index: int,
                *,
                selected: int = arrival_index,
                target: Path = path,
                aside: Path = root / "elsewhere",
                seen: list[int] = reached,
            ) -> None:
                """Set any occupant aside and write a new entry in its place."""
                if index == selected:
                    seen.append(index)
                    if target.exists():
                        os.rename(target, aside)
                    target.write_bytes(LATE)

            def interfere(
                *,
                active: pytest.MonkeyPatch = patches,
                action: Callable[[int], object] = arrive,
            ) -> None:
                """Start watching once the move is applied."""
                before_mutation(active, action)

            transaction, _ = _roll_back_move(source, destination, interfere=interfere)

        expected = [ORIGINAL, OLD_DESTINATION, *([LATE] if reached else [])]
        assert_that(file_versions(root)).contains(*expected)
        if reached:
            assert_that(path.read_bytes()).is_equal_to(LATE)
        else:
            assert_that(transaction.rollback_errors).is_empty()
            assert_that(arrival_index).is_greater_than(1)
            return
    pytest.fail("the rollback never ran without a late arrival")


@pytest.mark.parametrize("recreated", [False, True], ids=["clean", "conflict"])
def test_rollback_works_without_hard_links(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    recreated: bool,
) -> None:
    """A filesystem without hard links restores and preserves the same way."""
    source, destination = pair
    destination.write_bytes(OLD_DESTINATION)
    before = describe_tree(tmp_path)

    def unsupported(*args: object, **kwargs: object) -> None:
        """Reject hard links as exFAT does."""
        raise OSError(errno.ENOTSUP, "not supported")

    monkeypatch.setattr(os, "link", unsupported)

    transaction, _ = _roll_back_move(
        source,
        destination,
        interfere=lambda: recreated and source.write_bytes(NEW_SOURCE),
    )

    if recreated:
        assert_that(file_versions(tmp_path)).is_length(3)
        assert_that(file_versions(tmp_path)).contains(
            ORIGINAL,
            OLD_DESTINATION,
            NEW_SOURCE,
        )
        assert_that(transaction.rollback_errors).is_length(1)
    else:
        assert_that(transaction.rollback_errors).is_empty()
        assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("payload", [LATE, b""], ids=["with-data", "empty"])
def test_occupied_recovery_name_is_not_overwritten(
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
) -> None:
    """A recovery name that is already taken is skipped, not replaced."""
    source, destination = pair
    destination.write_bytes(OLD_DESTINATION)
    taken = destination.with_name(".b.jpg.taken.rec")
    taken.write_bytes(payload)
    names = iter(["taken", "free"])
    monkeypatch.setattr(
        recovery_module,
        "private_name",
        lambda path, end: path.with_name(f".{path.name}.{next(names)}{end}"),
    )

    transaction, log = _roll_back_move(
        source,
        destination,
        interfere=lambda: source.write_bytes(NEW_SOURCE),
    )

    kept = destination.with_name(".b.jpg.free.rec")
    assert_that(taken.read_bytes()).is_equal_to(payload)
    assert_that(kept.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(log.retained_paths).contains(kept)
    assert_that(transaction.rollback_errors).is_length(1)


@pytest.mark.parametrize("earlier", ["copy", "delete"])
def test_earlier_step_keeps_a_directory_holding_the_original(
    tmp_path: Path,
    pair: tuple[Path, Path],
    earlier: str,
) -> None:
    """Undoing an earlier step does not delete what the move had to keep."""
    source, destination = pair
    album = destination.parent
    destination.write_bytes(OLD_DESTINATION)
    template = tmp_path / "template"
    shutil.copytree(album, template)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            if earlier == "copy":
                first = txn.copy(template, album)
            else:
                first = txn.delete(album)
                shutil.copytree(template, album)
            txn.move(source, destination)
            source.write_bytes(NEW_SOURCE)
            raise RuntimeError("abort")

    assert_that(file_versions(tmp_path)).contains(ORIGINAL, NEW_SOURCE)
    assert_that(file_versions(tmp_path).count(OLD_DESTINATION)).is_equal_to(3)
    assert_that(transaction.rollback_errors).is_length(2)
    assert_that(first.status).is_equal_to(OperationStatus.APPLIED)
    assert_that(first.retained_paths).is_length(2)


def test_earlier_step_keeps_the_recreated_source(
    tmp_path: Path,
    pair: tuple[Path, Path],
) -> None:
    """Undoing the copy that made the source keeps its newer occupant."""
    template, destination = pair
    source = tmp_path / "staged.jpg"

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.copy(template, source)
            txn.move(source, destination)
            source.write_bytes(NEW_SOURCE)
            raise RuntimeError("abort")

    assert_that(source.read_bytes()).is_equal_to(NEW_SOURCE)
    assert_that(transaction.rollback_errors).is_length(2)


def test_failed_move_protects_its_data_from_earlier_steps(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Data left by a failed move survives the rollback of earlier steps."""
    source, _ = pair
    template, album = tmp_path / "template", tmp_path / "album"
    template.mkdir()
    (template / "b.jpg").write_bytes(OLD_DESTINATION)
    destination = album / "b.jpg"
    original_replace = Path.replace

    def fail_publish(self: Path, target: str | Path) -> Path:
        """Recreate the source, then refuse to publish the staged original."""
        if Path(target) == destination:
            source.write_bytes(NEW_SOURCE)
            raise OSError(errno.EIO, "injected")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_publish)

    transaction = FileSystemTransaction(backup=False)
    with transaction as txn:
        txn.copy(template, album)
        with pytest.raises(FileSystemRecoveryError) as failure:
            txn.move(source, destination)
        with pytest.raises(FileSystemRollbackError) as rollback_failure:
            txn.rollback_or_raise()

    assert_that(file_versions(tmp_path)).contains(ORIGINAL, NEW_SOURCE)
    assert_that(transaction.rollback_errors[0]).is_same_as(failure.value)
    assert_that(transaction.rollback_errors).is_length(2)
    assert_that(rollback_failure.value.context.details["retained_paths"]).contains(
        *[str(path) for path in failure.value.retained_paths],
    )


def test_partial_copy_is_kept_when_its_source_vanished(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The last remaining fragment of an original is not cleaned up."""
    source, destination = pair
    split_devices(monkeypatch)

    def interrupted_copy(*, source: Path, destination: Path, **_: object) -> None:
        """Copy the content, lose the source, then fail."""
        destination.write_bytes(source.read_bytes())
        source.unlink()
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(transaction_module, "copy_path", interrupted_copy)

    with pytest.raises(FileSystemRecoveryError) as failure:
        atomic_move(source, destination, backup=False)

    assert_that(file_versions(tmp_path)).is_equal_to([ORIGINAL])
    assert_that(failure.value.retained_paths).is_length(1)
    assert_that(failure.value.retained_paths[0].read_bytes()).is_equal_to(ORIGINAL)


def test_failed_move_keeps_a_backup_that_is_the_last_copy(
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backup outlives a failed move when its original is gone."""
    source, destination = pair
    destination.write_bytes(OLD_DESTINATION)

    def lose_destination(staged: Path, target: Path) -> bool:
        """Lose the overwritten file before it could be staged."""
        target.unlink()
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(_exclusive_rename, "exchange", lose_destination)

    with pytest.raises(FileSystemRecoveryError) as failure:
        atomic_move(source, destination)

    assert_that(source.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(failure.value.retained_paths).is_length(1)
    assert_that(failure.value.retained_paths[0].read_bytes()).is_equal_to(
        OLD_DESTINATION,
    )


def test_chained_moves_over_one_path_roll_back_cleanly(
    tmp_path: Path,
    pair: tuple[Path, Path],
) -> None:
    """A file restored from its staged copy is still recognized as the original."""
    first, destination = pair
    second = first.with_name("second.jpg")
    second.write_bytes(NEW_SOURCE)
    destination.write_bytes(OLD_DESTINATION)
    before = describe_tree(tmp_path)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(first, destination)
            txn.move(second, destination)
            raise RuntimeError("abort")

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_stuck_original_does_not_stand_in_for_the_prior_destination(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two files with equal bytes stay two files when recovery cannot finish."""
    source, destination = pair
    destination.write_bytes(ORIGINAL)

    def refuse(self: Path, target: str | Path) -> Path:
        """Refuse every rename."""
        raise OSError(errno.EIO, f"cannot rename {self} to {target}")

    transaction, log = _roll_back_move(
        source,
        destination,
        interfere=lambda: monkeypatch.setattr(Path, "replace", refuse),
    )

    assert_that(file_versions(tmp_path)).is_equal_to([ORIGINAL, ORIGINAL])
    assert_that(log.retained_paths).is_length(2)
    assert_that(transaction.rollback_errors).is_length(1)


def test_claim_entry_does_not_touch_an_unexpected_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry that fails the check is not moved, not even briefly."""
    path = tmp_path / "a.jpg"
    path.write_bytes(LATE)
    mutations: list[int] = []
    before_mutation(monkeypatch, mutations.append)
    report = recovery_module.RecoveryReport()

    held = recovery_module.claim_entry(path, matches=lambda _: False, report=report)

    assert_that(held).is_none()
    assert_that(mutations).is_empty()
    assert_that(report.retained).is_equal_to([path])


@devices
def test_rewritten_source_survives_the_undo_of_its_copy(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """A source rewritten after a move is named, so undoing its copy keeps it."""
    template, destination = pair
    source = tmp_path / "staged.jpg"
    destination.write_bytes(OLD_DESTINATION)
    if cross_device:
        split_devices(monkeypatch)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            copied = txn.copy(template, source)
            moved = txn.move(source, destination)
            source.write_bytes(NEW_SOURCE)
            destination.write_bytes(LATE)
            raise RuntimeError("abort")

    assert_that(file_versions(tmp_path)).contains(
        ORIGINAL,
        OLD_DESTINATION,
        NEW_SOURCE,
        LATE,
    )
    assert_that(moved.retained_paths).contains(source, destination)
    assert_that(copied.status).is_equal_to(OperationStatus.APPLIED)


def test_failed_move_names_a_source_it_never_set_aside(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copied move that fails before staging its source still protects it."""
    template, destination = pair
    source = tmp_path / "staged.jpg"
    split_devices(monkeypatch)
    split_rename = _exclusive_rename.rename_exclusive

    def fail_to_stage_source(self: Path, target: Path) -> None:
        """Rewrite both paths, then refuse to set the source aside."""
        if self == source and Path(target).parent == source.parent:
            source.write_bytes(NEW_SOURCE)
            destination.write_bytes(LATE)
            raise OSError(errno.EIO, "injected")
        split_rename(self, target)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(FileSystemRecoveryError) as failure:
        with transaction as txn:
            txn.copy(template, source)
            monkeypatch.setattr(
                _exclusive_rename, "rename_exclusive", fail_to_stage_source
            )
            txn.move(source, destination)

    assert_that(failure.value.retained_paths).contains(source, destination)
    assert_that(file_versions(tmp_path)).contains(ORIGINAL, NEW_SOURCE, LATE)


@devices
def test_unmovable_original_names_every_version(
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """A full disk while vacating the destination still names the new source."""
    source, destination = pair
    destination.write_bytes(OLD_DESTINATION)
    if cross_device:
        split_devices(monkeypatch)
    working_replace = Path.replace

    def refuse_destination(self: Path, target: str | Path) -> Path:
        """Refuse to move the destination aside."""
        if self == destination:
            raise OSError(errno.ENOSPC, "injected")
        return working_replace(self, target)

    def interfere() -> None:
        """Recreate the source and fill the disk."""
        source.write_bytes(NEW_SOURCE)
        monkeypatch.setattr(Path, "replace", refuse_destination)

    transaction, log = _roll_back_move(source, destination, interfere=interfere)

    assert_that(log.retained_paths).contains(source, destination)
    assert_that(_retained_versions(transaction)).contains(
        ORIGINAL,
        NEW_SOURCE,
        OLD_DESTINATION,
    )


@backup_modes
def test_retained_path_outlives_the_undo_of_an_earlier_move(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    backup: bool,
) -> None:
    """A path named as retained stays even if it equals the original."""
    first, middle = pair
    last = middle.with_name("c.jpg")
    split_devices(monkeypatch)

    transaction = FileSystemTransaction(backup=backup)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(first, middle)
            txn.move(middle, last)
            middle.write_bytes(ORIGINAL)
            raise RuntimeError("abort")

    assert_that(first.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(transaction.logs[1].retained_paths).is_equal_to((middle, last))
    for log in transaction.logs:
        assert_that(log.status).is_equal_to(OperationStatus.APPLIED)
        for path in log.retained_paths:
            assert_that(path.exists()).described_as(str(path)).is_true()


@devices
@pytest.mark.parametrize("later", ["copy", "move", "delete", "delete-folder"])
def test_abort_restores_a_moved_folder_whose_files_were_backed_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    later: str,
) -> None:
    """Backups made inside a moved folder do not count as a change to it."""
    album, moved = tmp_path / "inbox" / "album", tmp_path / "library" / "album"
    (album / "raw").mkdir(parents=True)
    moved.parent.mkdir()
    (album / "p.jpg").write_bytes(ORIGINAL)
    (album / "raw" / "p.dng").write_bytes(OLD_DESTINATION)
    replacement = tmp_path / "library" / "new.jpg"
    replacement.write_bytes(NEW_SOURCE)
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)

    transaction = FileSystemTransaction(backup=True)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(album, moved)
            if later == "delete-folder":
                log = txn.delete(moved / "raw")
            elif later == "delete":
                log = txn.delete(moved / "p.jpg")
            else:
                log = getattr(txn, later)(replacement, moved / "p.jpg")
            raise RuntimeError("abort")

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(log.backups).is_length(1)
    assert_that(log.backups[0].parent).is_equal_to(album / ".winnow-backups")
    assert_that(log.backups[0].exists()).is_true()


@devices
def test_foreign_file_beside_a_backup_still_counts_as_a_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """Only this transaction's own backups are ignored in a moved folder."""
    album, moved = tmp_path / "inbox" / "album", tmp_path / "library" / "album"
    album.mkdir(parents=True)
    moved.parent.mkdir()
    (album / "p.jpg").write_bytes(ORIGINAL)
    if cross_device:
        split_devices(monkeypatch)

    transaction = FileSystemTransaction(backup=True)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(album, moved)
            log = txn.delete(moved / "p.jpg")
            (log.backups[0].parent / "late.jpg").write_bytes(LATE)
            raise RuntimeError("abort")

    assert_that((moved / ".winnow-backups" / "late.jpg").read_bytes()).is_equal_to(
        LATE,
    )
    assert_that(transaction.logs[0].retained_paths).contains(moved)


@devices
def test_changed_link_target_is_a_changed_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
) -> None:
    """A link that gained or lost a trailing slash is not the moved link."""
    source, destination = tmp_path / "inbox" / "a", tmp_path / "library" / "b"
    source.parent.mkdir()
    destination.parent.mkdir()
    os.symlink("photo/", source)
    if cross_device:
        split_devices(monkeypatch)

    def relink() -> None:
        """Point the destination at the same name without its slash."""
        destination.unlink()
        os.symlink("photo", destination)

    transaction, log = _roll_back_move(source, destination, interfere=relink)

    assert_that(os.readlink(destination)).is_equal_to("photo")
    assert_that(log.retained_paths).contains(destination)
    assert_that(transaction.rollback_errors).is_length(1)


@pytest.mark.parametrize("edited", ["copy", "original"])
def test_edit_after_the_comparison_keeps_the_copy(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    edited: str,
) -> None:
    """A write between the comparison and the delete keeps the copy."""
    copy, original = tmp_path / "copy.jpg", pair[0]
    shutil.copy2(original, copy)
    written = copy if edited == "copy" else original

    def compare_then_edit(left: Path, right: Path, **options: Any) -> bool:
        """Compare, then write as a program with the file open would."""
        result = same_content(left, right, **options)
        info = written.stat()
        written.write_bytes(LATE[: len(ORIGINAL)].ljust(len(ORIGINAL)))
        os.utime(written, ns=(info.st_atime_ns, info.st_mtime_ns))
        return result

    monkeypatch.setattr(recovery_module, "same_content", compare_then_edit)
    report = recovery_module.RecoveryReport()

    deleted = recovery_module.discard_duplicate(copy, of=original, report=report)

    assert_that(deleted).is_false()
    assert_that(copy.exists()).is_true()
    assert_that(report.retained).is_equal_to([copy, original])


@pytest.mark.parametrize("alias", ["same-path", "linked-parent", "other-case"])
def test_discard_duplicate_refuses_the_same_entry(
    tmp_path: Path,
    pair: tuple[Path, Path],
    alias: str,
) -> None:
    """Two names for one directory entry are never taken for two copies."""
    original, _ = pair
    linked = tmp_path / "linked"
    linked.symlink_to(original.parent)
    path = {
        "same-path": original,
        "linked-parent": linked / original.name,
        "other-case": original.with_name(original.name.upper()),
    }[alias]
    report = recovery_module.RecoveryReport()

    deleted = recovery_module.discard_duplicate(path, of=original, report=report)

    assert_that(deleted).is_false()
    assert_that(original.read_bytes()).is_equal_to(ORIGINAL)
    assert_that(report.problems).is_length(1)


def test_discard_duplicate_removes_one_of_two_hard_links(
    pair: tuple[Path, Path],
) -> None:
    """A hard link is a second entry, so dropping one name loses nothing."""
    original, _ = pair
    second = original.with_name("second.jpg")
    os.link(original, second)
    report = recovery_module.RecoveryReport()

    deleted = recovery_module.discard_duplicate(second, of=original, report=report)

    assert_that(deleted).is_true()
    assert_that(second.exists()).is_false()
    assert_that(original.read_bytes()).is_equal_to(ORIGINAL)


def test_undoing_a_mkdir_keeps_a_retained_empty_folder(tmp_path: Path) -> None:
    """An empty folder that a conflict named is not removed as our own."""
    source, destination = tmp_path / "inbox", tmp_path / "library"

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            made = txn.mkdir(source)
            moved = txn.move(source, destination)
            source.mkdir()
            raise RuntimeError("abort")

    assert_that(moved.retained_paths).is_equal_to((source, destination))
    assert_that(source.is_dir()).is_true()
    assert_that(made.status).is_equal_to(OperationStatus.APPLIED)


def test_undoing_a_copy_keeps_a_file_inside_a_retained_folder(
    tmp_path: Path,
    pair: tuple[Path, Path],
) -> None:
    """Naming a recreated folder also protects the files inside it."""
    template, _ = pair
    album, moved = tmp_path / "album", tmp_path / "moved"
    album.mkdir()

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.copy(template, album / "p.jpg")
            txn.move(album, moved)
            album.mkdir()
            (album / "p.jpg").write_bytes(NEW_SOURCE)
            raise RuntimeError("abort")

    assert_that((album / "p.jpg").read_bytes()).is_equal_to(NEW_SOURCE)


def test_staged_content_of_a_failed_undo_is_named_and_kept(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy that cannot restore what it replaced protects its staged file."""
    source, _ = pair
    template, album = tmp_path / "template", tmp_path / "album"
    template.mkdir()
    replacement = tmp_path / "new.jpg"
    replacement.write_bytes(NEW_SOURCE)
    destination = album / "b.jpg"
    working_publish = recovery_module._publish_exclusive
    failures = count()

    def refuse_restore(*, staged: Path, target: Path, **options: Any) -> None:
        """Fail the first attempt to publish at the destination."""
        if target == destination and next(failures) == 0:
            raise OSError(errno.EIO, "injected")
        working_publish(staged=staged, target=target, **options)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.copy(template, album)
            txn.move(source, destination)
            overwritten = txn.copy(replacement, destination)
            monkeypatch.setattr(
                recovery_module,
                "_publish_exclusive",
                refuse_restore,
            )
            raise RuntimeError("abort")

    assert_that(file_versions(tmp_path)).contains(ORIGINAL)
    assert_that([path.read_bytes() for path in overwritten.retained_paths]).contains(
        ORIGINAL,
    )


def test_failed_copy_names_a_folder_it_could_not_put_back(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder stuck under its staging name is reported, not just left there."""
    source, _ = pair
    album = tmp_path / "album"
    album.mkdir()
    (album / "p.jpg").write_bytes(OLD_DESTINATION)
    working_replace = Path.replace

    def refuse_album(self: Path, target: str | Path) -> Path:
        """Refuse every rename onto the folder's own name."""
        if Path(target) == album:
            raise OSError(errno.EIO, "injected")
        return working_replace(self, target)

    monkeypatch.setattr(Path, "replace", refuse_album)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(FileSystemRecoveryError) as failure:
        with transaction as txn:
            txn.copy(source, album)

    (kept,) = failure.value.retained_paths
    assert_that((kept / "p.jpg").read_bytes()).is_equal_to(OLD_DESTINATION)
    assert_that(transaction.rollback_errors).is_equal_to((failure.value,))


@devices
@pytest.mark.parametrize("failing", ["backup", "publish"])
@pytest.mark.parametrize("later", ["copy", "move", "delete"])
def test_failed_step_inside_a_moved_folder_restores_the_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cross_device: bool,
    failing: str,
    later: str,
) -> None:
    """The step whose failure aborts everything leaves no trace in the folder."""
    album, moved = tmp_path / "inbox" / "album", tmp_path / "library" / "album"
    album.mkdir(parents=True)
    moved.parent.mkdir()
    (album / "p.jpg").write_bytes(ORIGINAL)
    replacement = moved.parent / "new.jpg"
    replacement.write_bytes(NEW_SOURCE)
    before = describe_tree(tmp_path)
    if cross_device:
        split_devices(monkeypatch)
    working_replace = Path.replace
    failures = count()

    def fail_once(self: Path, target: str | Path) -> Path:
        """Fail the first rename that stores the backup or uses the file."""
        storing = Path(target).suffix == ".bak"
        using = moved / "p.jpg" in (self, Path(target))
        if (storing if failing == "backup" else using) and next(failures) == 0:
            raise OSError(errno.ENOSPC, "injected")
        return working_replace(self, target)

    transaction = FileSystemTransaction(backup=True)
    with pytest.raises(FileSystemOperationError):
        with transaction as txn:
            txn.move(album, moved)
            monkeypatch.setattr(Path, "replace", fail_once)
            if failing == "publish":
                seam = "rename_exclusive" if later == "delete" else "exchange"
                monkeypatch.setattr(_exclusive_rename, seam, fail_once)
            if later == "delete":
                txn.delete(moved / "p.jpg")
            else:
                getattr(txn, later)(replacement, moved / "p.jpg")

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(list(tmp_path.rglob(".winnow-backups"))).is_empty()


def test_abort_restores_a_folder_that_returned_to_its_backup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backup that both copies of the folder hold is not a conflict."""
    album, moved = tmp_path / "inbox" / "album", tmp_path / "library" / "album"
    last = tmp_path / "archive" / "album"
    album.mkdir(parents=True)
    moved.parent.mkdir()
    last.parent.mkdir()
    (album / "p.jpg").write_bytes(ORIGINAL)
    before = describe_tree(tmp_path)
    split_devices(monkeypatch)

    transaction = FileSystemTransaction(backup=True)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(album, moved)
            txn.delete(moved / "p.jpg")
            txn.move(moved, last)
            txn.move(last, moved)
            raise RuntimeError("abort")

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
