"""The one record of paths that a rollback must not remove or replace.

A transaction undoes its steps newest first, and all of them share one
:class:`RecoveryLedger`. A step that cannot finish names every path that still
holds data there. Every step asks it before removing or replacing an entry, so a
path that was once named is still there when the rollback ends, whatever it holds.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from winnow.fs._compare import (
    EntryRecord,
    Folder,
    Identity,
    Level,
    Snapshot,
    entry_identity,
    entry_lineage,
    entry_present,
    is_empty_file,
    locate_entry,
    lookup_name,
    matches_snapshot,
    same_content,
    take_snapshot,
)
from winnow.fs._set_aside import SetAsideEntries
from winnow.fs.operation_log import OperationLog

_Marks = set[Path | Identity]


@dataclass(frozen=True, slots=True)
class _BackupRecord:
    """What a step wrote as a backup.

    Attributes:
        folder: Identity of the folder the backup is in. Together with the unique
            name it tells the backup from a copy of it that lies elsewhere.
        snapshot: Description of the backup and everything beneath it.
        identities: Identity of each entry of the backup. Empty files are left out,
            because a volume may number them anew.
    """

    folder: Identity | None
    snapshot: Snapshot | None
    identities: dict[PurePath, Identity | None]


@dataclass(slots=True)
class RecoveryLedger:
    """Paths holding data that a rollback has to keep, across all its steps.

    Every question is answered from an index, so undoing a step costs the same
    however many other steps the transaction has.

    Attributes:
        logs: Logs of the transaction, whose backups are never removed. They are
            complete before the first question about them.
        retained: Paths named by a step that could not restore prior state, as
            keys in the order they were named.
        stand_ins: Identity of a staged copy by the identity of the file it was
            restored for. Earlier steps recorded that file, not the copy.
        remade: Identity of each folder that the rollback made again, because
            nothing was left where an entry had to return to.
        set_aside: What the steps have set aside, and where that is.
    """

    logs: list[OperationLog] = field(default_factory=list)
    retained: dict[Path, None] = field(default_factory=dict)
    stand_ins: dict[Identity, Identity] = field(default_factory=dict)
    remade: set[Identity] = field(default_factory=set)
    set_aside: SetAsideEntries = field(default_factory=SetAsideEntries)
    _backup_records: dict[str, _BackupRecord] = field(default_factory=dict)
    _retained_marks: _Marks = field(default_factory=set)
    _enclosing_marks: _Marks = field(default_factory=set)
    _logs_by_backup_name: dict[str, OperationLog] | None = None

    def retain(self, *paths: Path) -> tuple[Path, ...]:
        """Protect paths for the rest of the rollback, skipping absent ones.

        Args:
            *paths: Paths that still hold data.

        Returns:
            Where the present ones are, without duplicates. Parent symlinks are
            resolved, because a later step may remove such a link.
        """
        present = dict.fromkeys(
            locate_entry(path) for path in paths if entry_present(path)
        )
        for path in present:
            if path not in self.retained:
                self.retained[path] = None
                lineage = entry_lineage(path)
                self._retained_marks |= _marks(lineage[:1])
                self._enclosing_marks |= _marks(lineage)
        return tuple(present)

    def holds(self, target: Path) -> bool:
        """Return whether removing a target would remove retained data.

        Args:
            target: Path a rollback step is about to remove or replace.

        Returns:
            Whether the target is, contains, or lies inside a retained path.
        """
        if not self.retained or not entry_present(target):
            return False
        lineage = entry_lineage(target)
        if lineage[0][1] is None:
            return True
        return not (
            self._enclosing_marks.isdisjoint(_marks(lineage[:1]))
            and self._retained_marks.isdisjoint(_marks(lineage))
        )

    def is_folder(self, path: Path, folder: Folder, *, missing: bool = False) -> bool:
        """Return whether a path still lies in the folder a step worked in.

        Args:
            path: Path of an entry, present or not.
            folder: Result of :func:`entry_folder` when the step was applied.
            missing: Accept missing folders below a recorded or remade ancestor.

        Returns:
            Whether the nearest existing folder is the recorded one or one the
            rollback remade.
        """
        if locate_entry(path).parent != folder[0][0]:
            return False
        for location, expected in folder if missing else folder[:1]:
            identity = entry_identity(location)
            if identity is not None:
                return identity == expected or identity in self.remade
            if entry_present(location):
                return False
        return False

    def unchanged(self, path: Path, record: EntryRecord | None) -> bool:
        """Return whether a path still holds the entry a step recorded."""
        if record is None or not self.recognizes(path, record):
            return False
        return matches_snapshot(path, record.snapshot, additions=self.unchanged_backups)

    def same_content(self, copy: Path, original: Path) -> bool:
        """Return whether a copy holds the same bytes as an original."""
        return same_content(
            copy,
            original,
            additions=self.unchanged_backups,
            omitted=self.set_aside.leave_out,
        )

    def recognizes(self, path: Path, record: EntryRecord) -> bool:
        """Return whether a path still leads to the entry a step recorded.

        The folder has to be the one the step worked in, or a link that took its
        place would lead to a file of the same name elsewhere. This says nothing
        about what was written to the entry since.

        Args:
            path: Recorded path, or a private name in the same folder.
            record: Evidence taken when the step was applied.

        Returns:
            Whether it is that entry, or the staged copy restored for it.
        """
        if not self.is_folder(path, record.folder):
            return False
        if record.renumbered:
            # Its number says nothing on this volume, and it holds no bytes.
            try:
                info = path.lstat()
            except OSError:
                return False
            return stat.S_ISREG(info.st_mode) and info.st_size == 0
        return self.is_same(path, record.identity)

    def is_same(self, path: Path, expected: Identity | None) -> bool:
        """Return whether an entry has a recorded identity, in whatever folder.

        Args:
            path: Path of the entry.
            expected: Identity the entry had when a step was applied.

        Returns:
            Whether it is that entry, or the staged copy restored for it.
        """
        current, seen = entry_identity(path), set[Identity]()
        while expected is not None and expected not in seen:
            if expected == current:
                return True
            seen.add(expected)
            expected = self.stand_ins.get(expected)
        return False

    def record_backup(self, backup: Path) -> None:
        """Record a backup that a step has just made, or put in another folder.

        Args:
            backup: Path of the backup.
        """
        snapshot = take_snapshot(backup)
        self._backup_records[lookup_name(backup.name)] = _BackupRecord(
            folder=entry_identity(backup.parent),
            snapshot=snapshot,
            identities={
                inner: entry_identity(backup / inner)
                for inner, detail in (snapshot or {}).items()
                if not is_empty_file(detail)
            },
        )

    def is_unchanged_backup(self, path: Path) -> bool:
        """Return whether a path still holds an unchanged backup of this batch."""
        record = self._backup_record(path)
        return (
            record is not None
            and matches_snapshot(path, record.snapshot)
            and all(self.is_same(path / i, id_) for i, id_ in record.identities.items())
        )

    def unchanged_backups(
        self,
        root: Path,
        entries: Iterable[PurePath],
    ) -> Iterator[PurePath]:
        """Pick what steps wrote as backups and nobody has changed since.

        Args:
            root: Directory that holds the entries.
            entries: Paths relative to ``root``.

        Returns:
            Iterator over each entry that is an unchanged backup.
        """
        return (r for r in entries if self.is_unchanged_backup(root / r))

    def drop_vanished_backups(self) -> None:
        """Stop logging backups that went away with a folder a step had made."""
        for log in self.logs:
            log.backups = tuple(path for path in log.backups if entry_present(path))

    def backups_in(self, root: Path) -> list[Path]:
        """Return this transaction's backups stored beneath a directory.

        Backup names are unique, so the directory is searched for known names
        instead of resolving every backup of the transaction.

        Args:
            root: Directory a later step may have written backups into.

        Returns:
            Where each of them is now.
        """
        if not self._backup_index() or root.is_symlink() or not root.is_dir():
            return []
        return [
            Path(folder, name)
            for folder, folders, files in os.walk(root)
            for name in (*folders, *files)
            if self._backup_record(Path(folder, name)) is not None
        ]

    def relocate_backups(self, root: Path) -> None:
        """Log where backups are that moved along with their directory.

        Args:
            root: Directory that holds the backups now.
        """
        for path in self.backups_in(root):
            name = lookup_name(path.name)
            log = self._backup_index()[name]
            log.backups = tuple(
                (
                    path.with_name(backup.name)
                    if lookup_name(backup.name) == name
                    else backup
                )
                for backup in log.backups
            )

    def _backup_record(self, path: Path) -> _BackupRecord | None:
        """Return the record of a logged backup if a path leads to that backup."""
        name = lookup_name(path.name)
        record = self._backup_records.get(name)
        if record is None or name not in self._backup_index():
            return None
        return record if entry_identity(path.parent) == record.folder else None

    def _backup_index(self) -> dict[str, OperationLog]:
        """Return the log of each backup by the name of the backup."""
        if self._logs_by_backup_name is None:
            self._logs_by_backup_name = {
                lookup_name(backup.name): log
                for log in self.logs
                for backup in log.backups
            }
        return self._logs_by_backup_name


def _marks(lineage: Iterable[Level]) -> _Marks:
    """Return the known locations and identities of some levels of a lineage."""
    return {mark for level in lineage for mark in level if mark is not None}
