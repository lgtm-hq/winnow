"""Byte-level tests that a move rollback never loses a version of any file."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
from assertpy import assert_that

from winnow.fs import (
    FileSystemOperationError,
    FileSystemRecoveryError,
    FileSystemRollbackError,
    FileSystemTransaction,
    OperationLog,
    OperationStatus,
    atomic_move,
)
from winnow.fs import _recovery as recovery_module
from winnow.fs import transaction as transaction_module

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


def _versions(root: Path) -> list[bytes]:
    """Return the bytes of every file beneath a root, hidden files included."""
    return [
        path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    ]


def _split_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every rename or hard link between two directories raise EXDEV."""
    original_replace = Path.replace
    original_link = os.link

    def replace(self: Path, target: str | Path) -> Path:
        """Rename only within one directory."""
        if self.parent != Path(target).parent:
            raise OSError(errno.EXDEV, "cross-device link")
        return original_replace(self, target)

    def link(
        src: str | Path,
        dst: str | Path,
        *,
        follow_symlinks: bool = True,
    ) -> None:
        """Hard link only within one directory."""
        if Path(src).parent != Path(dst).parent:
            raise OSError(errno.EXDEV, "cross-device link")
        original_link(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(os, "link", link)


def _tree(root: Path) -> dict[str, bytes | str]:
    """Describe every entry beneath a root except persistent backups."""
    tree: dict[str, bytes | str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".winnow-backups" in relative.parts:
            continue
        if path.is_symlink():
            tree[str(relative)] = f"-> {path.readlink()}"
        elif path.is_dir():
            tree[str(relative)] = "directory"
        else:
            tree[str(relative)] = path.read_bytes()
    return tree


def _retained_versions(transaction: FileSystemTransaction) -> list[bytes]:
    """Return the bytes stored at every path the rollback errors name."""
    return [
        version
        for error in transaction.rollback_errors
        if isinstance(error, FileSystemRecoveryError)
        for path in error.retained_paths
        for version in ([path.read_bytes()] if path.is_file() else _versions(path))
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


def _before_mutation(
    monkeypatch: pytest.MonkeyPatch,
    action: Callable[[int], object],
) -> None:
    """Call an action with a running index before each filesystem mutation."""
    indexes = count()

    def hook(original: Callable[..., object]) -> Callable[..., object]:
        """Wrap one mutating primitive."""

        def mutate(*args: object, **kwargs: object) -> object:
            """Run the action, then the wrapped primitive."""
            action(next(indexes))
            return original(*args, **kwargs)

        return mutate

    for owner, name in (
        (Path, "replace"),
        (Path, "unlink"),
        (Path, "mkdir"),
        (os, "link"),
        (shutil, "rmtree"),
        (shutil, "copy2"),
    ):
        monkeypatch.setattr(owner, name, hook(getattr(owner, name)))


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
        _split_devices(monkeypatch)

    transaction, log = _roll_back_move(
        source,
        destination,
        backup=backup,
        interfere=lambda: source.write_bytes(NEW_SOURCE),
    )

    assert_that(_versions(tmp_path)).contains(*expected)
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
    before = _tree(tmp_path)
    if cross_device:
        _split_devices(monkeypatch)

    transaction, log = _roll_back_move(source, destination, backup=backup)

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(log.status).is_equal_to(OperationStatus.ROLLED_BACK)
    assert_that(log.as_dict()).does_not_contain_key("retained_paths")
    assert_that(_tree(tmp_path)).is_equal_to(before)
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
        _split_devices(monkeypatch)

    def recreate() -> None:
        """Occupy the source with an empty directory."""
        source.mkdir()

    transaction, _ = _roll_back_move(source, destination, interfere=recreate)

    tree = _tree(tmp_path)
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
        _split_devices(monkeypatch)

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

    versions = _versions(tmp_path)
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
        before = _tree(root)
        reached: list[int] = []

        with monkeypatch.context() as patches:
            if cross_device:
                _split_devices(patches)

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
                _before_mutation(active, action)

            transaction, log = _roll_back_move(
                source,
                destination,
                backup=backup,
                interfere=interfere,
            )

        assert_that(_versions(root)).contains(ORIGINAL, OLD_DESTINATION)
        if recreated:
            assert_that(source.read_bytes()).is_equal_to(NEW_SOURCE)
        if log.status is OperationStatus.ROLLED_BACK:
            assert_that(_tree(root)).is_equal_to(before)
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
        before = _tree(root)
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
                _split_devices(patches)
            _before_mutation(patches, fail)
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

        assert_that(_versions(root)).contains(ORIGINAL, OLD_DESTINATION, *extra)
        if isinstance(failure, FileSystemRecoveryError):
            assert_that(failure.retained_paths).is_not_empty()
            assert_that(transaction.rollback_errors).contains(failure)
        else:
            assert_that(_tree(root)).is_equal_to(before)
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
                _split_devices(patches)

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
                _before_mutation(active, action)

            transaction, _ = _roll_back_move(source, destination, interfere=interfere)

        expected = [ORIGINAL, OLD_DESTINATION, *([LATE] if reached else [])]
        assert_that(_versions(root)).contains(*expected)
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
    before = _tree(tmp_path)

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
        assert_that(_versions(tmp_path)).is_length(3)
        assert_that(_versions(tmp_path)).contains(
            ORIGINAL,
            OLD_DESTINATION,
            NEW_SOURCE,
        )
        assert_that(transaction.rollback_errors).is_length(1)
    else:
        assert_that(transaction.rollback_errors).is_empty()
        assert_that(_tree(tmp_path)).is_equal_to(before)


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
        "uuid4",
        lambda: SimpleNamespace(hex=next(names)),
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

    assert_that(_versions(tmp_path)).contains(ORIGINAL, NEW_SOURCE)
    assert_that(_versions(tmp_path).count(OLD_DESTINATION)).is_equal_to(3)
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

    assert_that(_versions(tmp_path)).contains(ORIGINAL, NEW_SOURCE)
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
    _split_devices(monkeypatch)

    def interrupted_copy(*, source: Path, destination: Path) -> None:
        """Copy the content, lose the source, then fail."""
        destination.write_bytes(source.read_bytes())
        source.unlink()
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(transaction_module, "copy_path", interrupted_copy)

    with pytest.raises(FileSystemRecoveryError) as failure:
        atomic_move(source, destination, backup=False)

    assert_that(_versions(tmp_path)).is_equal_to([ORIGINAL])
    assert_that(failure.value.retained_paths).is_length(1)
    assert_that(failure.value.retained_paths[0].read_bytes()).is_equal_to(ORIGINAL)


def test_failed_move_keeps_a_backup_that_is_the_last_copy(
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backup outlives a failed move when its original is gone."""
    source, destination = pair
    destination.write_bytes(OLD_DESTINATION)

    def lose_destination(*, source: Path, destination: Path) -> None:
        """Lose the overwritten file before it could be staged."""
        del destination
        source.unlink()
        raise OSError(errno.EIO, "injected")

    monkeypatch.setattr(transaction_module, "copy_path", lose_destination)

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
    before = _tree(tmp_path)

    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(first, destination)
            txn.move(second, destination)
            raise RuntimeError("abort")

    assert_that(transaction.rollback_errors).is_empty()
    assert_that(_tree(tmp_path)).is_equal_to(before)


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

    assert_that(_versions(tmp_path)).is_equal_to([ORIGINAL, ORIGINAL])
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
    _before_mutation(monkeypatch, mutations.append)
    report = recovery_module.RecoveryReport()

    held = recovery_module.claim_entry(path, matches=lambda _: False, report=report)

    assert_that(held).is_none()
    assert_that(mutations).is_empty()
    assert_that(report.retained).is_equal_to([path])
