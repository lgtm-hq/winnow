"""Reverse one command without replacing any occupied name."""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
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
from winnow.fs._path_ops import sync_directory, sync_path, temporary_path
from winnow.fs.errors import FileSystemRecoveryError
from winnow.fs.operation_log import OperationLog, UndoEvidence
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


def _restore(
    source: Path,
    target: Path,
    expected: Content,
    prior: Version,
    paths: list[Path],
) -> Version:
    """Copy back privately and clean up a refused publication only if still safe."""
    staged = temporary_path(target)
    paths.append(staged)
    _path_ops.copy_path(source=source, destination=staged)
    sync_path(staged)
    stamp = _check(staged, expected)
    try:
        _check(source, expected, prior)
        return _rename(staged, target, stamp, expected)
    except OSError:
        if (
            entry_present(staged)
            and _stamp(staged) == stamp
            and _stamp(source) == prior
        ):
            staged.unlink()
            paths.remove(staged)
        raise


def _validate(log: OperationLog, source: Path, target: Path | None) -> UndoEvidence:
    """Reject missing evidence and unavailable restore locations before copying."""
    evidence = log.undo
    if evidence is None:
        raise OSError("no recorded identity for undo (legacy or untracked operation)")
    if log.operation == FileOperation.COPY:
        if target and same_entry(source, target):
            raise OSError("copy and original are one entry")
    elif entry_present(source) and (
        target is None or evidence.overwritten or not _is_other_spelling(source, target)
    ):
        raise OSError(f"restore target occupied at {source}")
    if len(log.backups) != int(target is None or evidence.overwritten):
        raise OSError("cannot undo without a retained backup")
    _exclusive_rename.check_exclusive_rename_support((target or source).parent)
    if evidence.copied:
        _exclusive_rename.check_exclusive_rename_support(source.parent)
    return evidence


def _check_pair(
    source: Path | None,
    target: Path,
    content: Content | None,
    original: Version | None = None,
) -> tuple[Version, Version | None]:
    """Check independent large files in parallel."""
    if source is None:
        return _check(target, content), None
    if isinstance(content, FileEvidence) and content.size >= 1024 * 1024:
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(_check, source, content, original)
            return _check(target, content), other.result()
    return _check(target, content), _check(source, content, original)


def _reverse(
    log: OperationLog, source: Path, target: Path | None, paths: list[Path]
) -> None:
    """An open writer can still edit a held file between the last check and unlink."""
    evidence = _validate(log, source, target)
    content, old = evidence.published, evidence.backup
    prior = _check(log.backups[0], old) if log.backups else None
    held = original = None
    if target is not None:
        if content is None:
            raise OSError(
                "no stable evidence for undo (unreadable, changing or a folder)"
            )
        retained = source if log.operation == FileOperation.COPY else None
        stamp, original = _check_pair(retained, target, content)
        if evidence.copied:
            original = _restore(target, source, content, stamp, paths)
        if original is not None or _is_other_spelling(source, target):
            private = temporary_path(target)
            paths.append(private)
            _exclusive_rename.rename_exclusive(target, private)
            if original is not None:
                held = private
            else:
                target = private
        if original is None:
            _rename(target, source, stamp, content)
    if prior and old is not None:
        _restore(log.backups[0], target or source, old, prior, paths)
    if held and original:
        # Read the copy again: a clock tick can hide an edit from its stamp.
        checked, verified = _check_pair(source, held, content, original)
        if _stamp(source) != verified or _stamp(held) != checked:
            raise OSError("copy changed during verification")
        held.unlink()
        sync_directory(held.parent)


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
            return  # Execution recorded a move onto itself.
        _reverse(log, source, target, paths)
    except (OSError, shutil.Error) as error:
        raise FileSystemRecoveryError(
            f"undo conflict: {error.strerror or error}",
            operation="fs.undo",
            file_path=source,
            retained_paths=paths,
        ) from error
