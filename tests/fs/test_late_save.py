"""A backup made before a late save gives no right to discard the save."""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import describe_tree, split_devices
from winnow.exceptions import PipelineError
from winnow.fs import (
    BackupOptions,
    FileSystemOperationError,
    FileSystemTransaction,
    _exclusive_rename,
    _guard,
    atomic_copy,
    atomic_delete,
    atomic_move,
)
from winnow.pipeline import CopyFile, DeleteFile, MoveFile


def _save_after_backup(
    monkeypatch: pytest.MonkeyPatch, target: Path, *, add: bool = False
) -> None:
    """Save as soon as the backup is published, preserving size and mtime."""
    replace = Path.replace

    def save(self: Path, destination: str | Path) -> Path:
        result = replace(self, destination)
        if result.suffix == ".bak":
            if add:
                (target / "added").write_bytes(b"late")
            else:
                leaf = target / "child" if target.is_dir() else target
                info = leaf.stat()
                leaf.write_bytes(b"late")
                os.utime(leaf, ns=(info.st_atime_ns, info.st_mtime_ns))
        return result

    monkeypatch.setattr(Path, "replace", save)


def _like_exfat(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offer neither an exchange nor an exclusive rename, as macOS does there."""

    def refuse(source: Path, destination: Path) -> None:
        raise _exclusive_rename.ExclusiveRenameUnsupportedError(
            errno.ENOTSUP, "exclusive rename is not supported on this filesystem"
        )

    monkeypatch.setattr(_exclusive_rename, "_RAW_SWAP", None)
    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", refuse)


@pytest.mark.parametrize("folder", [False, True], ids=["file", "folder"])
@pytest.mark.parametrize("op", ["move", "copy", "delete"])
def test_backed_changes_work_like_on_exfat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, folder: bool
) -> None:
    """Replacing and deleting must not need a rename the volume does not have."""
    a, b = tmp_path / "a", tmp_path / "b"
    for path, data in ((a, b"source"), (b, b"prev")):
        if folder:
            path.mkdir()
        (path / "child" if folder else path).write_bytes(data)
    _like_exfat(monkeypatch)
    if op == "delete":
        atomic_delete(b)
        assert_that(b.exists()).is_false()
    else:
        (atomic_copy if op == "copy" else atomic_move)(a, b)
        leaf = b / "child" if folder else b
        assert_that(leaf.read_bytes()).is_equal_to(b"source")
    assert_that(list(tmp_path.glob(".*.tmp"))).is_empty()
    kept = describe_tree(tmp_path / ".winnow-backups").values()
    assert_that(kept).contains(b"prev")


@pytest.mark.parametrize("op", ["move", "cross", "copy", "delete"])
@pytest.mark.parametrize(
    "change", ["file", "fallback", "exfat", "child", "added", "helper"]
)
def test_late_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, change: str
) -> None:
    """The actual entry taken must match the backup, including folder children."""
    a, b = tmp_path / "source", tmp_path / "disk" / "target"
    b.parent.mkdir()
    a.write_bytes(b"source")
    if change in ("added", "child"):
        b.mkdir()
        (b / "child").write_bytes(b"prev")
    else:
        b.write_bytes(b"prev")
    if op == "cross":
        split_devices(monkeypatch)
    if change == "fallback":
        monkeypatch.setattr(_exclusive_rename, "_RAW_SWAP", None)
    if change == "exfat":
        _like_exfat(monkeypatch)
    _save_after_backup(monkeypatch, b, add=change == "added")
    if change == "helper":
        with pytest.raises(FileSystemOperationError, match="changed"):
            if op == "delete":
                atomic_delete(b)
            else:
                (atomic_copy if op == "copy" else atomic_move)(a, b)
    else:
        kind = CopyFile if op == "copy" else MoveFile
        command = DeleteFile(b) if op == "delete" else kind(a, b)
        with pytest.raises(PipelineError, match="changed"):
            command.execute()
    expected: dict[str, str | bytes] = {"source": b"source", "disk": "directory"}
    if change in ("added", "child"):
        expected["disk/target"] = "directory"
        expected["disk/target/child"] = b"prev" if change == "added" else b"late"
        if change == "added":
            expected["disk/target/added"] = b"late"
    else:
        expected["disk/target"] = b"late"
    assert_that(describe_tree(tmp_path)).is_equal_to(expected)
    backups = b.parent / ".winnow-backups"
    assert_that(describe_tree(backups).values()).contains(b"prev")


@pytest.mark.parametrize("op", ["move", "copy", "delete"])
def test_arrival_during_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """A newer arrival stays at the name, and the message locates the late save."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"source")
    b.write_bytes(b"prev")
    _save_after_backup(monkeypatch, b)
    monkeypatch.setattr(_exclusive_rename, "_RAW_SWAP", None)
    rename = _exclusive_rename.rename_exclusive

    def arrive(source: Path, destination: Path) -> None:
        if destination == b:
            b.write_bytes(b"arrival")
        rename(source, destination)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", arrive)
    with pytest.raises(PipelineError) as caught:
        if op == "delete":
            DeleteFile(b).execute()
        else:
            (CopyFile if op == "copy" else MoveFile)(a, b).execute()
    (held,) = tmp_path.glob(".*.tmp")
    assert_that(str(caught.value)).contains(str(held))
    assert_that(describe_tree(tmp_path)).is_equal_to(
        {"a": b"source", "b": b"arrival", held.name: b"late"}
    )


@pytest.mark.parametrize("kind", [CopyFile, MoveFile], ids=["copy", "move"])
def test_arrival_after_folder_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: type[CopyFile | MoveFile]
) -> None:
    """Publishing into the name vacated by a folder must be exclusive."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"source")
    b.mkdir()
    (b / "child").write_bytes(b"prev")
    rename, replace = _exclusive_rename.rename_exclusive, Path.replace

    def arrive(source: Path, destination: Path) -> None:
        rename(source, destination)
        if source == b:
            b.write_bytes(b"arrival")

    def arrive_after_replace(self: Path, target: str | Path) -> Path:
        result = replace(self, target)
        if self == b:
            b.write_bytes(b"arrival")
        return result

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", arrive)
    monkeypatch.setattr(Path, "replace", arrive_after_replace)
    with pytest.raises(PipelineError) as caught:
        kind(a, b).execute()
    (held,) = tmp_path.glob(".*.tmp")
    assert_that(str(caught.value)).contains(str(held))
    assert_that(describe_tree(tmp_path)).is_equal_to(
        {
            "a": b"source",
            "b": b"arrival",
            held.name: "directory",
            f"{held.name}/child": b"prev",
        }
    )


def test_staging_cleanup(tmp_path: Path) -> None:
    """Refusing a nested backup must remove the staged copy."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"source")
    b.mkdir()
    with pytest.raises(PipelineError, match="nested"):
        CopyFile(a, b, backup=BackupOptions(directory=b / "backups")).execute()
    assert_that(describe_tree(tmp_path)).is_equal_to({"a": b"source", "b": "directory"})


def test_move_hard_links(tmp_path: Path) -> None:
    """Moving onto another link of the same file leaves only the target."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"source")
    b.hardlink_to(a)
    MoveFile(a, b).execute()
    assert_that(describe_tree(tmp_path)).is_equal_to({"b": b"source"})


@pytest.mark.parametrize("op", ["move", "cross", "copy"])
@pytest.mark.parametrize("arrival", [False, True], ids=["save", "save-and-arrival"])
def test_save_at_exchange(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, arrival: bool
) -> None:
    """Check both sides of the actual swap, even a racing swap back."""
    a, b = tmp_path / "source", tmp_path / "disk" / "target"
    b.parent.mkdir()
    a.write_bytes(b"source")
    b.write_bytes(b"prev")
    if op == "cross":
        split_devices(monkeypatch)
    exchange = _exclusive_rename.exchange
    held: list[Path] = []

    def race(staged: Path, target: Path) -> bool:
        if not held:
            target.write_bytes(b"late")
            held.append(staged)
        elif arrival:
            # The other program moves the published file away and saves a new one.
            target.rename(tmp_path / "away")
            target.write_bytes(b"arrival")
        return exchange(staged, target)

    monkeypatch.setattr(_exclusive_rename, "exchange", race)
    with pytest.raises(PipelineError, match="changed") as caught:
        (CopyFile if op == "copy" else MoveFile)(a, b).execute()
    expected: dict[str, str | bytes] = {"disk": "directory", "disk/target": b"late"}
    if not arrival or op != "move":
        expected["source"] = b"source"
    if arrival:
        expected["away"] = b"source"
        expected[str(held[0].relative_to(tmp_path))] = b"arrival"
        assert_that(str(caught.value)).contains(str(held[0]))
    assert_that(describe_tree(tmp_path)).is_equal_to(expected)


@pytest.mark.parametrize("helper", [False, True], ids=["command", "helper"])
@pytest.mark.parametrize("tick", [False, True], ids=["later", "same-tick"])
@pytest.mark.parametrize("op", ["move", "cross", "copy"])
def test_second_save_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, tick: bool, helper: bool
) -> None:
    """A save into the published file is named, and never handed to the source."""
    a, b = tmp_path / "source", tmp_path / "disk" / "target"
    b.parent.mkdir()
    a.write_bytes(b"source")
    os.utime(a, ns=(10**18, 10**18))
    b.write_bytes(b"prev")
    if op == "cross":
        split_devices(monkeypatch)
    matches = _guard._matches
    held: list[Path] = []

    def save_again(entry: Path, *rest: Any) -> bool:
        """Save twice: before the swap was noticed, and during the comparison."""
        held.append(entry)
        entry.write_bytes(b"late")
        b.write_bytes(b"SECOND")
        if tick:
            os.utime(b, ns=(10**18, 10**18))
        return matches(entry, *rest)

    monkeypatch.setattr(_guard, "_matches", save_again)
    failure = FileSystemOperationError if helper else PipelineError
    with pytest.raises(failure, match="changed") as caught:
        if helper:
            (atomic_copy if op == "copy" else atomic_move)(a, b)
        else:
            (CopyFile if op == "copy" else MoveFile)(a, b).execute()
    tree = describe_tree(tmp_path)
    assert_that(tree["disk/target"]).is_equal_to(b"late")
    assert_that(tree[str(held[0].relative_to(tmp_path))]).is_equal_to(b"SECOND")
    assert_that(str(caught.value)).contains(str(held[0]), str(b))
    assert_that(tree.get("source", b"source")).is_equal_to(b"source")


def test_interrupted_delete_puts_the_file_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C while the file is compared must not leave it under a hidden name."""
    target = tmp_path / "a"
    target.write_bytes(b"source")

    def interrupt(*_: Any) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(_guard, "_matches", interrupt)
    with pytest.raises(KeyboardInterrupt):
        atomic_delete(target)
    assert_that(describe_tree(tmp_path)).is_equal_to({"a": b"source"})


@pytest.mark.parametrize("backup", [True, False], ids=["backed", "unbacked"])
@pytest.mark.parametrize("prior", [b"prev", b"source", None], ids=["old", "same", "-"])
def test_failure_after_publishing_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prior: bytes | None, backup: bool
) -> None:
    """A copy that fails after the swap puts the old file back."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"source")
    if prior is not None:
        b.write_bytes(prior)
    before = describe_tree(tmp_path)

    def fail(_: Path) -> None:
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr("winnow.fs._copy.sync_directory", fail)
    with pytest.raises(FileSystemOperationError, match="disk error"):
        atomic_copy(a, b, backup=backup)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(list(tmp_path.rglob("*.bak"))).is_empty()


@pytest.mark.parametrize("backup", [True, False], ids=["backed", "unbacked"])
@pytest.mark.parametrize("source", ["b", "b/sub"], ids=["itself", "inside"])
def test_failure_after_publishing_a_copy_over_its_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, backup: bool
) -> None:
    """The source is found where the swap put it, and everything goes back."""
    (tmp_path / "b" / "sub").mkdir(parents=True)
    (tmp_path / "b" / "sub" / "f").write_bytes(b"source")
    (tmp_path / "b" / "g").write_bytes(b"prev")
    before = describe_tree(tmp_path)

    def fail(_: Path) -> None:
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr("winnow.fs._copy.sync_directory", fail)
    with pytest.raises(FileSystemOperationError, match="disk error"):
        atomic_copy(tmp_path / source, tmp_path / "b", backup=backup)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("stuck", [False, True], ids=["undone", "copy-stuck"])
def test_commit_after_a_caught_failure_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stuck: bool
) -> None:
    """A step that failed and was undone does not hide what earlier ones set aside."""
    folder, target = tmp_path / "folder", tmp_path / "target"
    folder.mkdir()
    (folder / "f").write_bytes(b"one")
    (tmp_path / "other").write_bytes(b"other")

    def fail(_: Path) -> None:
        raise OSError(errno.EIO, "disk error")

    with FileSystemTransaction() as transaction:
        transaction.copy(folder, target)
        transaction.delete(target / "f")
        with monkeypatch.context() as patch:
            patch.setattr("winnow.fs._copy.sync_directory", fail)
            if stuck:
                patch.setattr("winnow.fs._recovery.remove_path", fail)
            with pytest.raises(FileSystemOperationError) as caught:
                transaction.copy(tmp_path / "other", target)
    assert_that(list(tmp_path.rglob(".*.tmp"))).is_empty()
    left = list(tmp_path.rglob(".*.rec"))
    assert_that(left).is_length(1 if stuck else 0)
    for path in left:
        assert_that(path.read_bytes()).is_equal_to(b"other")
        assert_that(str(caught.value)).contains(str(path))
    assert_that(target.is_dir()).is_true()


@pytest.mark.parametrize("op", ["copy", "delete"])
def test_failed_step_lets_earlier_steps_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """What an earlier step set aside in a folder is no difference to its backup."""
    folder, target = tmp_path / "folder", tmp_path / "target"
    folder.mkdir()
    (folder / "f").write_bytes(b"one")
    (tmp_path / "other").write_bytes(b"other")
    before = describe_tree(tmp_path)
    rename = _exclusive_rename.rename_exclusive

    def fail(source: Path, destination: Path) -> None:
        if source == target:
            raise OSError(errno.EIO, "disk error")
        rename(source, destination)

    with pytest.raises(FileSystemOperationError, match="disk error"):
        with FileSystemTransaction() as transaction:
            transaction.copy(folder, target)
            transaction.delete(target / "f")
            monkeypatch.setattr(_exclusive_rename, "rename_exclusive", fail)
            if op == "delete":
                transaction.delete(target)
            else:
                transaction.copy(tmp_path / "other", target)
    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("op", ["copy", "delete"])
def test_keep_last_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """Keep the backup if a concurrent removal makes it the last copy."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"source")
    b.write_bytes(b"prev")
    replace = Path.replace

    def vanish(self: Path, target: str | Path) -> Path:
        result = replace(self, target)
        if result.suffix == ".bak":
            b.unlink()
        return result

    monkeypatch.setattr(Path, "replace", vanish)
    with pytest.raises(PipelineError) as caught:
        (CopyFile(a, b) if op == "copy" else DeleteFile(b)).execute()
    (backup,) = tmp_path.rglob("*.bak")
    assert_that(str(caught.value)).contains(str(backup))
    assert_that(backup.read_bytes()).is_equal_to(b"prev")
    assert_that(describe_tree(tmp_path)).is_equal_to({"a": b"source"})
