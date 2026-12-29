"""Reverse one file command without replacing any occupied name."""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from winnow.fs import _exclusive_rename
from winnow.fs._compare import (
    FileEvidence,
    Identity,
    entry_identity,
    entry_present,
    file_evidence,
    file_version,
    locate_entry,
)
from winnow.fs._path_ops import sync_directory, temporary_path
from winnow.fs.backup import stage_restore
from winnow.fs.errors import FileSystemRecoveryError
from winnow.fs.operation_log import OperationLog, UndoEvidence
from winnow.fs.operations import FileOperation, OperationStatus


def _check_parent(path: Path, expected: Identity | None) -> None:
    """Refuse a different working directory or a redirected parent."""
    if expected is None or entry_identity(locate_entry(path).parent) != expected:
        raise OSError(f"parent changed for {path}")


def _check_source(path: Path, evidence: UndoEvidence, published: FileEvidence) -> None:
    """Do not retire the last copy of any version."""
    original = file_evidence(path)
    if (
        original is None
        or original.identity != evidence.original
        or original.sha256 != published.sha256
    ):
        raise OSError(f"original changed at {path}")


def _check_copy(
    source: Path,
    target: Path,
    evidence: UndoEvidence,
    published: FileEvidence,
) -> None:
    """Check both copies together. Neither may change while reading the other."""
    first, second = file_version(source.lstat()), file_version(target.lstat())
    if first[0] != evidence.original or second[0] != published.identity:
        raise OSError("copy or original replaced")
    if first[1] != published.size or second[1] != published.size:
        raise OSError("copy or original resized")
    if published.size >= 1024 * 1024:
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(_check_source, source, evidence, published)
            published.check(target)
            other.result()
    else:
        published.check(target)
        _check_source(source, evidence, published)
    if first != file_version(source.lstat()) or second != file_version(target.lstat()):
        raise OSError("copy or original changed during verification")


def _validate(
    log: OperationLog,
    source: Path,
    destination: Path | None,
) -> UndoEvidence:
    """Check all public paths before touching any of them."""
    evidence = log.undo
    if evidence is None or evidence.version != 1:
        raise OSError("no recorded identity for undo (legacy or untracked operation)")
    _check_parent(source, evidence.source_parent)
    if destination is not None:
        _check_parent(destination, evidence.destination_parent)
    if log.operation != FileOperation.COPY and entry_present(source):
        raise OSError(f"restore target occupied at {source}")
    needs_backup = destination is None or evidence.overwritten
    if len(log.backups) != int(needs_backup) or needs_backup != (
        evidence.backup is not None
    ):
        raise OSError("cannot undo without a retained backup and its identity")
    _exclusive_rename.check_exclusive_rename_support((destination or source).parent)
    if destination is not None:
        if evidence.published is None:
            raise OSError("missing regular file identity for undo")
        if log.operation == FileOperation.COPY:
            _check_copy(source, destination, evidence, evidence.published)
        else:
            evidence.published.check(destination)
    if evidence.backup is not None:
        evidence.backup.check(log.backups[0])
    return evidence


def _rename(source: Path, destination: Path, expected: FileEvidence) -> None:
    """Claim the name exclusively, then check what actually moved."""
    _exclusive_rename.rename_exclusive(source, destination)
    sync_directory(destination.parent)
    if source.parent != destination.parent:
        sync_directory(source.parent)
    expected.check(destination)


def _reverse(
    log: OperationLog,
    source: Path,
    destination: Path | None,
    paths: list[Path],
) -> None:
    """Stage any restore before vacating a name. Keep uncertain data on failure."""
    evidence = _validate(log, source, destination)
    target = destination or source
    restore: tuple[Path, FileEvidence] | None = None
    if evidence.backup is not None:
        staged = temporary_path(target)
        paths.append(staged)
        restore = staged, stage_restore(log.backups[0], staged, evidence.backup)
    held = None
    if destination is not None and evidence.published is not None:
        if log.operation == FileOperation.MOVE:
            _rename(destination, source, evidence.published)
        else:
            held = temporary_path(destination)
            paths.append(held)
            _exclusive_rename.rename_exclusive(destination, held)
            if restore is not None:
                evidence.published.check(held)
    if restore is not None:
        _rename(restore[0], target, restore[1])
    if held is not None and evidence.published is not None:
        _check_copy(source, held, evidence, evidence.published)
        held.unlink()
        sync_directory(held.parent)


def undo_file(
    log: OperationLog,
    operation: FileOperation,
    source: Path,
    destination: Path | None = None,
) -> None:
    """Reverse a file command using its own paths and the logged evidence.

    Args:
        log: Operation record from execution.
        operation: Command's expected operation.
        source: Original source path.
        destination: Original transfer destination, absent for deletes.

    Raises:
        FileSystemRecoveryError: When the record or disk disagrees, or the
            reversal cannot finish. All potential recovery paths are named.
    """
    paths = [source, *log.backups]
    if destination is not None:
        paths.append(destination)
    try:
        if (
            log.status != OperationStatus.APPLIED
            or log.operation != operation
            or log.source != source
            or log.destination != destination
        ):
            raise OSError("operation record does not match command")
        _reverse(log, source, destination, paths)
    except (OSError, shutil.Error) as error:
        raise FileSystemRecoveryError(
            f"undo conflict: {error}",
            operation="fs.undo",
            file_path=source,
            retained_paths=paths,
        ) from error
