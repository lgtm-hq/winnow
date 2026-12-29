"""Reconcile an interruption immediately after each reverse filesystem effect."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import split_devices
from winnow.exceptions import PipelineError, WinnowError
from winnow.fs import OperationLog, _exclusive_rename, _path_ops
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


def _inventory(root: Path) -> dict[Path, bytes]:
    """Include the backup and all private files."""
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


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


def _stop_after(
    patch: pytest.MonkeyPatch, count: int, failure: type[BaseException]
) -> None:
    """Raise after the syscall, before its caller can record success."""

    def wrap(original: Callable[..., None]) -> Callable[..., None]:
        def effect(*args: object, **kwargs: object) -> None:
            nonlocal count
            original(*args, **kwargs)
            count -= 1
            if count == 0:
                raise failure("stopped")

        return effect

    patch.setattr(_path_ops, "copy_path", wrap(_path_ops.copy_path))
    patch.setattr(
        _exclusive_rename, "rename_exclusive", wrap(_exclusive_rename.rename_exclusive)
    )
    patch.setattr(Path, "unlink", wrap(Path.unlink))


def _rebuild(command: Command, record: dict[str, object]) -> Command:
    rebuilt = Command.from_dict(command.to_dict())
    rebuilt._log = OperationLog.from_dict(json.loads(json.dumps(record)))
    return rebuilt


@pytest.mark.parametrize("rebuild", [False, True], ids=["retry", "rebuild"])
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
    rebuild: bool,
) -> None:
    """Report exactly the effects on disk and run only the remaining ones."""
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    a.write_bytes(b"ORIGINAL")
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
    expected.update({p: p.read_bytes() for p in log.backups})
    with monkeypatch.context() as patch:
        _stop_after(patch, count, failure)
        with pytest.raises(
            PipelineError if failure is OSError else KeyboardInterrupt
        ) as caught:
            command.undo()
    error = caught.value
    report = error.__cause__ if isinstance(error, KeyboardInterrupt) else error
    if not isinstance(report, WinnowError):
        pytest.fail("missing recovery details")
    for path in _inventory(tmp_path):
        assert_that(str(report)).contains(str(path))
    stopped = log.as_dict()
    if rebuild:
        command = _rebuild(command, stopped)
    result = command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(expected)
    progress = stopped["progress"]
    if not isinstance(progress, dict):
        pytest.fail("missing progress")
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


def test_restore_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An I/O error starting the restore leaves a verified move-back."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    command = MoveFile(a, b)
    log = command.execute()

    def fail(**_: object) -> None:
        raise OSError("no space")

    with monkeypatch.context() as patch:
        patch.setattr(_path_ops, "copy_path", fail)
        with pytest.raises(PipelineError, match="no space") as caught:
            command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(
        {a: b"ORIGINAL", log.backups[0]: b"OLD-DEST"}
    )
    assert_that(caught.value.context.details["progress"]).is_equal_to(
        log.as_dict()["progress"]
    )
    assert_that(command.undo().done).is_equal_to(_STEPS["move-over"])
    assert_that(b.read_bytes()).is_equal_to(b"OLD-DEST")


@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_unfinished_copy_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[BaseException]
) -> None:
    """A copy stopped halfway must not block the next attempt."""
    a = tmp_path / "a"
    a.write_bytes(b"ORIGINAL")
    command = DeleteFile(a)
    log = command.execute()
    before = _inventory(tmp_path)

    def partial(*, source: Path, destination: Path) -> None:
        destination.write_bytes(source.read_bytes()[:3])
        raise failure("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(_path_ops, "copy_path", partial)
        with pytest.raises((PipelineError, KeyboardInterrupt)):
            command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)
    if log.progress is None:
        pytest.fail("missing progress")
    assert_that(log.progress.done).is_empty()
    assert_that(log.progress.pending).is_none()
    assert_that(command.undo().complete).is_true()
    assert_that(a.read_bytes()).is_equal_to(b"ORIGINAL")


def test_unfinished_copy_is_kept_when_its_source_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Part of the content is better than none once the backup is gone."""
    a = tmp_path / "a"
    a.write_bytes(b"ORIGINAL")
    command = DeleteFile(a)
    log = command.execute()

    def partial(*, source: Path, destination: Path) -> None:
        destination.write_bytes(source.read_bytes()[:3])
        source.write_bytes(b"CHANGED")
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(_path_ops, "copy_path", partial)
        with pytest.raises(KeyboardInterrupt) as caught:
            command.undo()
    stage = next(tmp_path.glob("*.tmp"))
    assert_that(str(caught.value.__cause__)).contains(str(stage))
    if log.progress is None:
        pytest.fail("missing progress")
    assert_that(log.progress.pending).is_equal_to("backup_staged")
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)
