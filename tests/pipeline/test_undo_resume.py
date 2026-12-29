"""Reconcile an interruption immediately after each reverse filesystem effect."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import split_devices
from winnow.exceptions import PipelineError, WinnowError
from winnow.fs import OperationLog, _exclusive_rename, _path_ops, _undo
from winnow.fs.operation_log import UndoProgress, UndoStep
from winnow.pipeline import Command, CopyFile, DeleteFile, MoveFile

_RESTORE = ("backup_staged", "backup_restored")
_RETURN = ("original_staged", "original_restored")
_COPY = ("copy_held", "copy_removed")
_STEPS = {
    "move": ("original_restored",),
    "move-over": ("original_restored", *_RESTORE),
    "copy": _COPY,
    "copy-over": ("copy_held", *_RESTORE, "copy_removed"),
    "delete": _RESTORE,
    "cross": (*_RETURN, *_COPY),
    "cross-over": (*_RETURN, "copy_held", *_RESTORE, "copy_removed"),
}


def _file(path: Path) -> tuple[bytes, int, int]:
    info = path.stat()
    return path.read_bytes(), info.st_mode, info.st_mtime_ns


def _inventory(root: Path) -> dict[Path, tuple[bytes, int, int]]:
    """Include the backup and all private files."""
    return {p: _file(p) for p in root.rglob("*") if p.is_file()}


def test_missing_backup(tmp_path: Path) -> None:
    """Discover missing recovery data before moving the original back."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    command = MoveFile(a, b)
    log = command.execute()
    log.backups[0].unlink()
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)


def _interrupt(*args: object, **kwargs: object) -> None:
    raise KeyboardInterrupt("again")


def _stop_after(
    patch: pytest.MonkeyPatch,
    count: int,
    failure: type[BaseException],
    twice: bool = False,
) -> None:
    """Raise after the syscall, before its caller can record success."""

    def wrap(original: Callable[..., None]) -> Callable[..., None]:
        def effect(*args: object, **kwargs: object) -> None:
            nonlocal count
            original(*args, **kwargs)
            count -= 1
            if count == 0:
                if twice:
                    patch.setattr(_undo, "_preflight", _interrupt)
                raise failure("stopped")

        return effect

    patch.setattr(_undo, "sync_path", wrap(_path_ops.sync_path))
    patch.setattr(
        _exclusive_rename, "rename_exclusive", wrap(_exclusive_rename.rename_exclusive)
    )
    patch.setattr(Path, "unlink", wrap(Path.unlink))


def _rebuild(command: Command, record: dict[str, object]) -> Command:
    rebuilt = Command.from_dict(command.to_dict())
    rebuilt._log = OperationLog.from_dict(json.loads(json.dumps(record)))
    return rebuilt


@pytest.mark.parametrize("rebuild", ["retry", "rebuild", "twice"])
@pytest.mark.parametrize(
    "failure", [OSError, KeyboardInterrupt], ids=["error", "ctrl-c"]
)
@pytest.mark.parametrize(
    ("op", "count"),
    [
        pytest.param(op, i, id=f"{op}-{step}")
        for op, steps in _STEPS.items()
        for i, step in enumerate(steps, 1)
    ],
)
def test_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    op: str,
    count: int,
    failure: type[BaseException],
    rebuild: str,
) -> None:
    """Report exactly the effects on disk and run only the remaining ones."""
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    a.write_bytes(b"ORIGINAL")
    a.chmod(0o754)
    os.utime(a, (1000000000, 1000000000))
    if op.endswith("-over"):
        b.write_bytes(b"OLD-DEST")
    if op.startswith("cross"):
        split_devices(monkeypatch)
    command: Command = (
        DeleteFile(a)
        if op == "delete"
        else CopyFile(a, b) if op.startswith("copy") else MoveFile(a, b)
    )
    expected = _inventory(tmp_path)
    log = command.execute()
    initial = log.as_dict()
    expected.update({p: _file(p) for p in log.backups})
    with monkeypatch.context() as patch:
        _stop_after(patch, count, failure, rebuild == "twice")
        interrupted = rebuild == "twice" or failure is KeyboardInterrupt
        with pytest.raises(
            KeyboardInterrupt if interrupted else PipelineError
        ) as caught:
            command.undo()
    error = caught.value
    report = error.__cause__ if isinstance(error, KeyboardInterrupt) else error
    if not isinstance(report, WinnowError):
        pytest.fail("missing recovery details")
    for path in _inventory(tmp_path):
        assert_that(str(report)).contains(str(path))
    stopped = log.as_dict()
    if rebuild != "retry":
        command = _rebuild(command, stopped)
    result = command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(expected)
    progress = stopped["progress"]
    if not isinstance(progress, dict):
        pytest.fail("missing progress")
    if rebuild == "twice":
        assert_that(str(error)).contains("again")
        # A copy that returned is done, whatever happens to its check.
        if not _STEPS[op][count - 1].endswith("_staged"):
            assert_that(progress["pending"]).is_equal_to(_STEPS[op][count - 1])
            count -= 1
    assert_that(progress["done"]).is_equal_to(list(_STEPS[op][:count]))
    assert_that(progress["complete"]).is_equal_to(count == len(_STEPS[op]))
    assert_that(report.context.details["progress"]).is_equal_to(stopped["progress"])
    assert_that(result.done).is_equal_to(_STEPS[op])
    assert_that(result.complete).is_true()
    with monkeypatch.context() as patch:
        _stop_after(patch, 1, AssertionError)
        assert_that(command.undo()).is_equal_to(result)
        assert_that(_rebuild(command, initial).undo().complete).is_true()
    assert_that(_inventory(tmp_path)).is_equal_to(expected)


@pytest.mark.parametrize(
    "change", ["source", "arrival", "held", "stage", "backup", "lost"]
)
def test_changed_between_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A verified prefix alone never authorizes another mutation."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    command = CopyFile(a, b)
    log = command.execute()
    with monkeypatch.context() as patch:
        _stop_after(patch, 2, KeyboardInterrupt)
        with pytest.raises(KeyboardInterrupt):
            command.undo()
    paths = {
        "source": a,
        "arrival": b,
        "backup": log.backups[0],
        "held": next(tmp_path.glob("*.held.tmp")),
        "stage": next(tmp_path.glob("*.backup.tmp")),
    }
    if change == "lost":
        log.backups[0].unlink()
    else:
        paths[change].write_bytes(b"MODIFIED")
    before = _inventory(tmp_path)
    retry = _rebuild(command, log.as_dict())
    with pytest.raises(PipelineError) as caught:
        retry.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)
    assert_that(caught.value.context.details["progress"]).is_equal_to(
        log.as_dict()["progress"]
    )
    for path in paths.values():
        assert_that(str(caught.value)).contains(str(path))


@pytest.mark.parametrize("edited", ["stage", "backup"])
def test_late_arrival_keeps_an_edited_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: str
) -> None:
    """An edit within one clock tick shows in the content, not in the times."""
    a = tmp_path / "a"
    a.write_bytes(b"ORIGINAL")
    command = DeleteFile(a)
    log = command.execute()
    monkeypatch.setattr(_undo, "file_version", lambda info: (info.st_ino, info.st_size))

    def arrive(staged: Path, _: Path) -> None:
        (staged if edited == "stage" else log.backups[0]).write_bytes(b"MODIFIED")
        a.write_bytes(b"ARRIVAL")
        raise FileExistsError(17, "taken")

    with monkeypatch.context() as patch:
        patch.setattr(_exclusive_rename, "rename_exclusive", arrive)
        with pytest.raises(PipelineError):
            command.undo()
    before = _inventory(tmp_path)
    assert_that(before).is_length(3)
    a.unlink()
    with pytest.raises(PipelineError):
        command.undo()
    assert_that(next(tmp_path.glob("*.tmp")).read_bytes()).is_equal_to(
        b"MODIFIED" if edited == "stage" else b"ORIGINAL"
    )


def test_edited_stage_survives_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A different content after the copy returned is an edit, not our leftover."""
    a = tmp_path / "a"
    a.write_bytes(b"ORIGINAL")
    command = DeleteFile(a)
    command.execute()
    copy = _path_ops.copy_path

    def edit(*, source: Path, destination: Path) -> None:
        copy(source=source, destination=destination)
        destination.write_bytes(b"SOMETHING ELSE")

    with monkeypatch.context() as patch:
        patch.setattr(_path_ops, "copy_path", edit)
        with pytest.raises(PipelineError):
            command.undo()
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)


def test_whole_second_dates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A disk that keeps whole seconds must not make an undo impossible."""
    split_devices(monkeypatch)
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    a.write_bytes(b"ORIGINAL")
    command = MoveFile(a, b)
    command.execute()
    os.utime(b, ns=(1234567890_987654321,) * 2)
    copy = _path_ops.copy_path

    def coarse(*, source: Path, destination: Path) -> None:
        copy(source=source, destination=destination)
        os.utime(destination, (1234567890, 1234567890))

    monkeypatch.setattr(_path_ops, "copy_path", coarse)
    assert_that(command.undo().complete).is_true()
    assert_that(a.read_bytes()).is_equal_to(b"ORIGINAL")
    assert_that(b.exists()).is_false()


def test_record_without_the_spelling_field(tmp_path: Path) -> None:
    """A record from an earlier version still reverses a case-only move."""
    a, b = tmp_path / "a", tmp_path / "A"
    a.write_bytes(b"ORIGINAL")
    if not b.exists():
        pytest.skip("needs a case-insensitive disk")
    command = MoveFile(a, b)
    record = command.execute().as_dict()
    undo = record["undo"]
    if not isinstance(undo, dict):
        pytest.fail("missing evidence")
    del undo["spelling"]
    assert_that(_rebuild(command, record).undo().complete).is_true()
    assert_that([p.name for p in tmp_path.iterdir()]).is_equal_to(["a"])


def test_early_interrupt_names_the_private_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry that stops before its first step still names what is left."""
    a = tmp_path / "a"
    a.write_bytes(b"ORIGINAL")
    command = DeleteFile(a)
    command.execute()
    with monkeypatch.context() as patch:
        _stop_after(patch, 1, KeyboardInterrupt)
        with pytest.raises(KeyboardInterrupt):
            command.undo()
    with monkeypatch.context() as patch:
        patch.setattr(_undo, "_steps", _interrupt)
        with pytest.raises(KeyboardInterrupt) as caught:
            command.undo()
    assert_that(str(caught.value.__cause__)).contains(str(next(tmp_path.glob("*.tmp"))))
    assert_that(command.undo().complete).is_true()


def test_restore_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An I/O error starting the restore leaves a verified move-back."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    command = MoveFile(a, b)
    expected = _inventory(tmp_path)
    log = command.execute()
    expected[log.backups[0]] = expected.pop(b)

    def fail(**_: object) -> None:
        raise OSError("no space")

    with monkeypatch.context() as patch:
        patch.setattr(_path_ops, "copy_path", fail)
        with pytest.raises(PipelineError, match="no space") as caught:
            command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(expected)
    assert_that(caught.value.context.details["progress"]).is_equal_to(
        log.as_dict()["progress"]
    )
    assert_that(command.undo().done).is_equal_to(_STEPS["move-over"])
    assert_that(b.read_bytes()).is_equal_to(b"OLD-DEST")


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
@pytest.mark.parametrize("stop", ["partial", "cleanup", "changed"])
def test_unfinished_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
    stop: str,
) -> None:
    """Remove a partial copy only while its source still holds the content."""
    a = tmp_path / "a"
    a.write_bytes(b"ORIGINAL")
    command = DeleteFile(a)
    log = command.execute()
    before = _inventory(tmp_path)

    def partial(*, source: Path, destination: Path) -> None:
        destination.write_bytes(source.read_bytes()[:3])
        if stop == "changed":
            source.write_bytes(b"CHANGED")
        raise failure("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(_path_ops, "copy_path", partial)
        if stop == "cleanup":
            patch.setattr(_undo, "sync_directory", _interrupt)
        interrupted = stop == "cleanup" or failure is KeyboardInterrupt
        with pytest.raises(
            KeyboardInterrupt if interrupted else PipelineError
        ) as caught:
            command.undo()
    if log.progress is None:
        pytest.fail("missing progress")
    assert_that(log.progress.done).is_empty()
    pending = None if stop == "partial" else "backup_staged"
    assert_that(log.progress.pending).is_equal_to(pending)
    if stop == "changed":
        stage = next(tmp_path.glob("*.tmp"))
        assert_that(str(caught.value.__cause__)).contains(str(stage))
        before = _inventory(tmp_path)
        with pytest.raises(PipelineError):
            command.undo()
        assert_that(_inventory(tmp_path)).is_equal_to(before)
    else:
        assert_that(_inventory(tmp_path)).is_equal_to(before)
        assert_that(command.undo().complete).is_true()
        assert_that(a.read_bytes()).is_equal_to(b"ORIGINAL")


@pytest.mark.parametrize("op", ["delete", "cross", "same", "case"])
@pytest.mark.parametrize("again", [False, True])
def test_restore_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, again: bool
) -> None:
    """Full bytes do not prove copy2 completed or an overwrite was undone."""
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    a.write_bytes(b"same")
    a.chmod(0o751)
    os.utime(a, (1234567890, 1234567890))
    if op == "case":
        b = a.with_name("A")
    if op == "same":
        b.write_bytes(a.read_bytes())
        b.chmod(0o640)
    if op == "cross":
        split_devices(monkeypatch)
    command: Command = {"delete": DeleteFile(a), "same": CopyFile(a, b)}.get(
        op, MoveFile(a, b)
    )
    expected = _inventory(tmp_path)
    log = command.execute()
    expected.update({p: _file(p) for p in log.backups})
    if op != "same":
        with monkeypatch.context() as patch:
            if op == "case":
                _stop_after(patch, 1, KeyboardInterrupt, again)
            else:
                patch.setattr(shutil, "copystat", _interrupt)
                if again:
                    patch.setattr(Path, "unlink", _interrupt)
            with pytest.raises(KeyboardInterrupt):
                command.undo()
    if again:
        command = _rebuild(command, log.as_dict())
    command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(expected)


@pytest.mark.parametrize("bad", ["pending", "done", "move", "copy"])
def test_invalid_restore(tmp_path: Path, bad: str) -> None:
    """Reject alien steps and never certify two names for one restored inode."""
    a, b = tmp_path / "a", tmp_path / "b"
    for path in (a, b):
        path.write_bytes(b"same")
        os.utime(path, (1234567890, 1234567890))
    command = CopyFile(a, b) if bad == "copy" else MoveFile(a, b)
    log = command.execute()
    if bad == "pending":
        log.progress = UndoProgress(pending=UndoStep.COPY_REMOVED)
    elif bad == "done":
        log.progress = UndoProgress(done=(UndoStep.ORIGINAL_STAGED,))
        b.rename(b.with_name(f".{log.progress.token.hex}.original.tmp"))
    elif bad == "copy":
        b.unlink()
        b.hardlink_to(a)
        command.undo()
        assert_that(a.samefile(b)).is_false()
        return
    else:
        a.hardlink_to(b)
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)
