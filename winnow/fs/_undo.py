"""Reverse one command without replacing any occupied name."""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from winnow.fs import _exclusive_rename, _path_ops
from winnow.fs._compare import (
    Content,
    FileEvidence,
    Version,
    entry_present,
    file_evidence,
    file_version,
    same_entry,
)
from winnow.fs._move import _is_other_spelling
from winnow.fs._path_ops import sync_directory, sync_path
from winnow.fs.errors import FileSystemRecoveryError
from winnow.fs.operation_log import OperationLog, UndoEvidence, UndoProgress, UndoStep
from winnow.fs.operations import FileOperation, OperationStatus


def _stamp(path: Path) -> Version:
    return file_version(path.lstat())


def _check(
    path: Path, expected: Content | None, known: Version | None = None
) -> Version:
    """Reuse a read only within one undo while the entry stays unchanged."""
    if expected is None:
        raise OSError("no stable evidence for undo (unreadable, changing or a folder)")
    stamp = _stamp(path)
    if stamp != known and (
        isinstance(expected, FileEvidence)
        and stamp[1] != expected.size
        or file_evidence(path) != expected
        or _stamp(path) != stamp
    ):
        raise OSError(f"content changed at {path}")
    return stamp


def _rename(path: Path, target: Path, stamp: Version, expected: Content) -> Version:
    """Rename changes ctime. Check the other fields before accepting publication."""
    _exclusive_rename.rename_exclusive(path, target)
    sync_directory(target.parent)
    if path.parent != target.parent:
        sync_directory(path.parent)
    after = _stamp(target)
    # Keep the pre-rename stamp for revalidation before retiring another copy.
    return stamp if after[:-1] == stamp[:-1] else _check(target, expected)


def _validate(log: OperationLog, source: Path, target: Path | None) -> UndoEvidence:
    """Reject missing evidence and unavailable restore locations before copying."""
    evidence = log.undo
    if evidence is None:
        raise OSError("no recorded identity for undo (legacy or untracked operation)")
    if len(log.backups) != int(target is None or evidence.overwritten):
        raise OSError("cannot undo without a retained backup")
    _exclusive_rename.check_exclusive_rename_support((target or source).parent)
    if evidence.copied:
        _exclusive_rename.check_exclusive_rename_support(source.parent)
    return evidence


def _read_all(files: dict[Path, Content]) -> dict[Path, Version]:
    """Read independent large files in parallel."""
    if len(files) > 1 and any(
        isinstance(c, FileEvidence) and c.size >= 1024 * 1024 for c in files.values()
    ):
        with ThreadPoolExecutor(max_workers=len(files)) as pool:
            reads = {p: pool.submit(_check, p, c) for p, c in files.items()}
            return {p: read.result() for p, read in reads.items()}
    return {p: _check(p, c) for p, c in files.items()}


@dataclass(frozen=True)
class _Step:
    """One exclusive copy, rename or unlink, with the content it must preserve."""

    name: UndoStep
    src: Path
    dst: Path | None
    content: Content
    copy: bool = False


def _steps(
    log: OperationLog, source: Path, target: Path | None, progress: UndoProgress
) -> list[_Step]:
    """Derive private names from one nonce. Never take an unlink path from a row."""
    evidence = _validate(log, source, target)
    steps = []
    held = None
    content = evidence.published
    token = progress.token.hex
    if target is not None:
        if content is None:
            raise OSError(
                "no stable evidence for undo (unreadable, changing or a folder)"
            )
        if evidence.copied:
            stage = source.with_name(f".{token}.original.tmp")
            steps.append(_Step(UndoStep.ORIGINAL_STAGED, target, stage, content, True))
            steps.append(_Step(UndoStep.ORIGINAL_RESTORED, stage, source, content))
        if log.operation == FileOperation.COPY or evidence.copied:
            held = target.with_name(f".{token}.held.tmp")
            steps.append(_Step(UndoStep.COPY_HELD, target, held, content))
        else:
            if evidence.spelling and not evidence.overwritten:
                stage = target.with_name(f".{token}.original.tmp")
                steps.append(_Step(UndoStep.ORIGINAL_STAGED, target, stage, content))
                target = stage
            steps.append(_Step(UndoStep.ORIGINAL_RESTORED, target, source, content))
    if log.backups:
        old = evidence.backup
        if old is None:
            raise OSError("no stable backup evidence for undo")
        restore = target or source
        stage = restore.with_name(f".{token}.backup.tmp")
        steps.append(_Step(UndoStep.BACKUP_STAGED, log.backups[0], stage, old, True))
        steps.append(_Step(UndoStep.BACKUP_RESTORED, stage, restore, old))
    if held and content is not None:
        steps.append(_Step(UndoStep.COPY_REMOVED, held, None, content))
    return steps


def _expected(
    log: OperationLog, source: Path, steps: list[_Step], count: int
) -> dict[Path, Content | None]:
    """Replay only path expectations. No filesystem access."""
    expected: dict[Path, Content | None] = {}
    if log.operation == FileOperation.COPY:
        expected[source] = steps[0].content
    for step in steps:
        expected.setdefault(step.src, step.content)
        if step.dst:
            expected.setdefault(step.dst, None)
    for step in steps[:count]:
        if not step.copy:
            expected[step.src] = None
        if step.dst:
            expected[step.dst] = step.content
    return expected


def _metadata(src: Path, dst: Path) -> None:
    """copy2 sets permissions and timestamps after writing the last byte."""
    before, after = src.lstat(), dst.lstat()
    if (before.st_mode, before.st_mtime_ns) != (after.st_mode, after.st_mtime_ns):
        raise OSError(f"metadata changed at {dst}")


def _location(path: Path | None, steps: list[_Step]) -> Path | None:
    """Follow a copy or its reference through later renames and removal."""
    for step in steps:
        if not step.copy and step.src == path:
            path = step.dst
    return path


def _preflight(
    log: OperationLog, source: Path, steps: list[_Step], count: int
) -> dict[Path, Version]:
    """Verify every surviving version before the first remaining mutation."""
    expected = _expected(log, source, steps, count)
    for path, content in expected.items():
        if content is None and entry_present(path):
            if (
                steps[0].name == UndoStep.ORIGINAL_STAGED
                and not steps[0].copy
                and path in (source, log.destination)
                and log.destination
                and _is_other_spelling(source, log.destination)
            ):
                continue
            raise OSError(f"restore target occupied at {path}")
    for i, step in enumerate(steps[:count]):
        if step.copy and isinstance(step.content, FileEvidence):
            later = steps[i + 1 : count]
            reference = _location(step.src, later)
            restored = _location(step.dst, later)
            if reference and restored:
                _metadata(reference, restored)
    checked = _read_all({p: c for p, c in expected.items() if c is not None})
    target = log.destination
    if count and target and log.backups and source in checked and target in checked:
        if checked[source][0] == checked[target][0]:
            raise OSError("the restored names still share a file")
    return checked


def _drop_unfinished(step: _Step) -> None:
    """Only copy_path returning proves metadata was copied too."""
    if step.dst and entry_present(step.dst) and not same_entry(step.src, step.dst):
        _check(step.src, step.content)
        step.dst.unlink()
        sync_directory(step.dst.parent)


def _apply(step: _Step, source: Path, stamps: dict[Path, Version]) -> None:
    """Publish to free names only. Recheck both copies before retiring one."""
    src, dst, content = step.src, step.dst, step.content
    if dst is None:
        # An edit to either copy can fit in one clock tick.
        checked = _read_all({source: content, src: content})
        if (
            same_entry(source, src)
            or _stamp(source) != checked[source]
            or _stamp(src) != checked[src]
        ):
            raise OSError("copy changed during verification")
        src.unlink()
        sync_directory(src.parent)
    elif step.copy:
        sync_path(dst)
        stamps[dst] = _check(dst, content)
        _check(src, content, stamps[src])
        if isinstance(content, FileEvidence):
            _metadata(src, dst)
    else:
        stamps[dst] = _rename(src, dst, stamps[src], content)


def _start(
    log: OperationLog, source: Path, steps: list[_Step], progress: UndoProgress
) -> tuple[int, dict[Path, Version]]:
    """Also recognise a completed reversal whose success record was lost."""
    target = log.destination
    if (
        target
        and log.undo
        and (log.operation == FileOperation.COPY or log.undo.overwritten)
        and same_entry(source, target)
    ):
        raise OSError("restore target occupied by the same entry")
    names = tuple(step.name for step in steps)
    count = len(progress.done)
    if progress.done != names[:count] or (progress.complete and count != len(names)):
        raise OSError("undo progress does not match command")
    # A case-only move can expose both spellings through the same entry.
    if not count and steps[0].name == UndoStep.ORIGINAL_STAGED and not steps[0].copy:
        if source.name in os.listdir(source.parent):
            count = len(steps)
    if progress.pending:
        if count >= len(steps) or progress.pending != steps[count].name:
            raise OSError("pending step does not match command")
        if steps[count].copy:
            _drop_unfinished(steps[count])
        else:
            with contextlib.suppress(OSError):
                return count + 1, _preflight(log, source, steps, count + 1)
    try:
        return count, _preflight(log, source, steps, count)
    except OSError:
        if not progress.pending and count < len(steps):
            with contextlib.suppress(OSError):
                return len(steps), _preflight(log, source, steps, len(steps))
        raise


def _copy(log: OperationLog, step: _Step, before: UndoProgress) -> None:
    """Leave pending in place if even cleaning up the partial copy is interrupted."""
    if step.copy and step.dst:
        try:
            _path_ops.copy_path(source=step.src, destination=step.dst)
        except _path_ops.NameTakenError:
            log.progress = before
            raise
        except (OSError, KeyboardInterrupt):
            with contextlib.suppress(OSError):
                _drop_unfinished(step)
                log.progress = before
            raise


def _reverse(
    log: OperationLog, source: Path, target: Path | None, paths: list[Path]
) -> None:
    """Publish intent before every effect, including cleanup during recovery."""
    progress = log.progress or UndoProgress()
    steps = _steps(log, source, target, progress)
    names = tuple(step.name for step in steps)
    paths.extend(step.dst for step in steps if step.dst and step.dst not in paths)
    log.progress = replace(progress, complete=False)
    count, stamps = _start(log, source, steps, progress)
    log.progress = replace(
        progress, done=names[:count], complete=count == len(steps), pending=None
    )
    if count and count < len(steps) and steps[count - 1].copy:
        sync_path(steps[count].src)
    for i, step in enumerate(steps[count:], count):
        before = log.progress
        after = replace(before, done=names[: i + 1], complete=i + 1 == len(steps))
        log.progress = replace(before, pending=step.name)
        _copy(log, step, before)
        try:
            _apply(step, source, stamps)
        except (OSError, KeyboardInterrupt) as error:
            with contextlib.suppress(OSError):
                _preflight(log, source, steps, i + 1)
                log.progress = after
            if i and steps[i - 1].copy and isinstance(error, FileExistsError):
                prior = steps[i - 1]
                with contextlib.suppress(OSError):
                    if (
                        _stamp(step.src) == stamps[step.src]
                        and _stamp(prior.src) == stamps[prior.src]
                    ):
                        log.progress = replace(
                            before, done=names[: i - 1], pending=prior.name
                        )
                        step.src.unlink()
                        log.progress = replace(log.progress, pending=None)
            raise
        log.progress = after


def undo_file(
    log: OperationLog,
    operation: FileOperation,
    source: Path,
    destination: Path | None = None,
) -> None:
    """Reverse a matching operation or name every potential recovery path."""
    source = Path(source)
    target = Path(destination) if destination is not None else None
    paths = [source, *log.backups]
    if target is not None:
        paths.append(target)
    try:
        if log.status != OperationStatus.APPLIED or (
            log.operation,
            log.source,
            log.destination,
        ) != (operation, source, target):
            raise OSError("operation record does not match command")
        if operation == FileOperation.MOVE and log.undo and not log.created_paths:
            log.progress = UndoProgress(complete=True)
            return  # Execution recorded a move onto itself.
        _reverse(log, source, target, paths)
    except (OSError, KeyboardInterrupt) as error:
        log.progress = log.progress or UndoProgress()
        reason = error.strerror if isinstance(error, OSError) else "interrupted"
        failure = FileSystemRecoveryError(
            f"undo conflict: {reason or error}",
            operation="fs.undo",
            file_path=source,
            retained_paths=[
                p
                for p in paths
                if p in (source, target, *log.backups) or entry_present(p)
            ],
            details={"progress": log.progress.as_dict()},
        )
        if isinstance(error, KeyboardInterrupt):
            error.add_note(str(failure))
            raise error from failure
        raise failure from error
