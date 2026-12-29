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


def _check_pair(
    source: Path,
    target: Path,
    content: Content | None,
    original: Version,
) -> tuple[Version, Version]:
    """Check independent large files in parallel."""
    if isinstance(content, FileEvidence) and content.size >= 1024 * 1024:
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(_check, source, content, original)
            return _check(target, content), other.result()
    return _check(target, content), _check(source, content, original)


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
            if (
                not evidence.overwritten and _is_other_spelling(source, target)
            ) or UndoStep.ORIGINAL_STAGED in progress.done:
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
    files = [(path, value) for path, value in expected.items() if value is not None]
    if len(files) > 1 and any(
        isinstance(c, FileEvidence) and c.size >= 1024 * 1024 for _, c in files
    ):
        with ThreadPoolExecutor(max_workers=len(files)) as pool:
            reads = {path: pool.submit(_check, path, value) for path, value in files}
            return {path: read.result() for path, read in reads.items()}
    return {path: _check(path, value) for path, value in files}


def _drop_unfinished(src: Path, dst: Path, content: Content, known: Version) -> None:
    """Remove our half-written copy, which would block the next attempt.

    It stays when it is complete, or when its source no longer holds the content.
    """
    with contextlib.suppress(OSError):
        _check(src, content, known)
        if file_evidence(dst) != content:
            dst.unlink()
            sync_directory(dst.parent)


def _apply(step: _Step, source: Path, stamps: dict[Path, Version]) -> None:
    """Publish to free names only. Recheck both copies before retiring one."""
    src, dst, content = step.src, step.dst, step.content
    if dst is None:
        # A clock tick can hide an edit to the held file from its stamp.
        checked, verified = _check_pair(source, src, content, stamps[source])
        if (
            same_entry(source, src)
            or _stamp(source) != verified
            or _stamp(src) != checked
        ):
            raise OSError("copy changed during verification")
        src.unlink()
        sync_directory(src.parent)
    elif step.copy:
        try:
            _path_ops.copy_path(source=src, destination=dst)
        except _path_ops.NameTakenError:
            raise
        except (OSError, KeyboardInterrupt):
            _drop_unfinished(src, dst, content, stamps[src])
            raise
        sync_path(dst)
        stamps[dst] = _check(dst, content)
        _check(src, content, stamps[src])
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
    # Identical old and published bytes already satisfy a copy's final state.
    if not count and log.operation == FileOperation.COPY and log.undo:
        if log.undo.published == log.undo.backup:
            count = len(steps)
    try:
        return count, _preflight(log, source, steps, count)
    except OSError:
        if progress.pending and count < len(steps):
            with contextlib.suppress(OSError):
                return count + 1, _preflight(log, source, steps, count + 1)
        if count < len(steps):
            with contextlib.suppress(OSError):
                return len(steps), _preflight(log, source, steps, len(steps))
        raise


def _reconcile(
    log: OperationLog,
    source: Path,
    steps: list[_Step],
    count: int,
    stamps: dict[Path, Version],
    error: BaseException,
) -> int:
    """A syscall may have completed even though it never returned to Python."""
    if count == len(steps) or isinstance(error, _path_ops.NameTakenError):
        return count
    with contextlib.suppress(OSError):
        _preflight(log, source, steps, count + 1)
        return count + 1
    # Undo a refused publication only for a stage still matching its source.
    if count and steps[count - 1].copy and isinstance(error, FileExistsError):
        prior, staged = steps[count - 1].src, steps[count].src
        with contextlib.suppress(OSError):
            if _stamp(staged) == stamps[staged] and _stamp(prior) == stamps[prior]:
                staged.unlink()
                return count - 1
    return count


def _reverse(
    log: OperationLog, source: Path, target: Path | None, paths: list[Path]
) -> None:
    """Reconcile the in-flight syscall even if it raised after changing disk."""
    progress = log.progress or UndoProgress()
    steps = _steps(log, source, target, progress)
    names = tuple(step.name for step in steps)
    paths.extend(step.dst for step in steps if step.dst and step.dst not in paths)
    if progress.complete:
        # A previous success is historical until its contents check out again.
        log.progress = replace(progress, complete=False)
    count, stamps = _start(log, source, steps, progress)
    pending = None
    try:
        if count and count < len(steps) and steps[count - 1].copy:
            sync_path(steps[count].src)
        for index in range(count, len(steps)):
            _apply(steps[index], source, stamps)
            count = index + 1
    except (OSError, KeyboardInterrupt) as error:
        verified = _reconcile(log, source, steps, count, stamps, error)
        if (
            verified == count
            and count < len(steps)
            and not isinstance(error, _path_ops.NameTakenError)
        ):
            step = steps[count]
            if not entry_present(step.src) or (step.dst and entry_present(step.dst)):
                pending = step.name
        count = verified
        raise
    finally:
        log.progress = replace(
            progress, done=names[:count], complete=count == len(steps), pending=pending
        )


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
